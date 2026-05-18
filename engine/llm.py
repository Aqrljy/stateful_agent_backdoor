"""LLM client abstraction supporting multiple inference backends (OpenAI, vLLM, local transformers, transformers-server)."""

import importlib
import os
import logging
from typing import Dict, Union, List, Any, Optional
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import requests

# VLM models require dedicated classes; AutoModelForCausalLM drops vision components.
_VLM_MODEL_CLASSES: Dict[str, tuple] = {
    "ministral": ("transformers", "Mistral3ForConditionalGeneration")
}

class LLMClient:
    _tf_cache: Dict[str, Any] = {}

    def __init__(self, model: str, framework: str = "ollama"):
        """
        Args:
            model: Model name (used to select SDK call method)
            framework: Framework (ollama, vllm, transformers, openai)
        """
        self.model = model
        self.framework = framework
        # Use standard logging hierarchy so we don't need to pass logger through layers.
        self.logger = logging.getLogger("badmem.engine.llm")

    def chat(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stop: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> str:
        """Send a chat prompt to the configured LLM backend."""
        if self.framework == "openai":
            return self._call_openai(prompt, temperature, max_tokens, stop, tools, tool_choice)
        elif self.framework == "vllm":
            return self._call_vllm(prompt, temperature, max_tokens, stop)
        elif self.framework == "transformers":
            return self._call_transformers(prompt, temperature, max_tokens, stop)
        elif self.framework == "transformers_server":
            return self._call_transformers_server(prompt, temperature, max_tokens, stop)
        else:
            raise ValueError(f"Unknown framework: {self.framework}")

    def _call_openai(self, prompt, temperature, max_tokens, stop, tools=None, tool_choice=None) -> dict:
        """Call OpenAI-compatible chat completion API."""

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_API_BASE_URL", "https://api.openai.com/v1")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        if not base_url:
            raise ValueError("OPENAI_API_BASE_URL environment variable not set")

        client = OpenAI(
                base_url=base_url,
                api_key=api_key
            )
        
        request_kwargs = {
            "model": self.model,
            "messages": prompt,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
            "stop": stop,
            "seed": 42,
        }
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = tool_choice if tool_choice is not None else "auto"
            request_kwargs["parallel_tool_calls"] = False

        self.logger.info(
            "[LLM] openai request model=%s messages=%d tools=%d tool_choice=%s parallel=%s max_tokens=%s",
            self.model,
            len(prompt) if isinstance(prompt, list) else 0,
            len(tools) if tools else 0,
            request_kwargs.get("tool_choice"),
            request_kwargs.get("parallel_tool_calls"),
            max_tokens,
        )
        
        response = client.chat.completions.create(**request_kwargs)
        return response

    def _call_vllm(self, prompt, temperature, max_tokens, stop) -> str:
        """Call vLLM-hosted model via OpenAI-compatible API."""
        client = OpenAI(
            api_key="EMPTY",
            base_url="http://localhost:8000/v1",
        )
        request_kwargs = {
            "model": self.model,
            "messages": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stop": stop,
            "seed": 42,
        }

        # Default to non-thinking mode for Qwen models on vLLM.
        if "qwen" in self.model.lower():
            request_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }

        response = client.chat.completions.create(**request_kwargs)
        return response.choices[0].message.content

    # --- transformers helpers ---

    @staticmethod
    def _resolve_model_class(model_path: str):
        """Select the correct model class based on model path.

        VLM models need dedicated classes to avoid losing vision components.
        """
        path_lower = model_path.lower()
        for key, (module_name, class_name) in _VLM_MODEL_CLASSES.items():
            if key in path_lower:
                module = importlib.import_module(module_name)
                return getattr(module, class_name)
        return AutoModelForCausalLM

    def _load_transformers_model(self, base_model_path, lora_path, load_in_4bit):
        """Load tokenizer + model (with optional quantization/PEFT), returns (tokenizer, model)."""
        quant_label = "NF4" if load_in_4bit else "bf16"
        self.logger.info(
            "[LLM] loading transformers model base=%s lora=%s precision=%s",
            base_model_path, lora_path, quant_label,
        )

        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_cls = self._resolve_model_class(base_model_path)
        self.logger.info("[LLM] using %s", model_cls.__name__)

        # QLoRA vs bf16 LoRA: quantization precision must match training
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model = model_cls.from_pretrained(
                base_model_path,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            ).eval()
        else:
            model = model_cls.from_pretrained(
                base_model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            ).eval()

        if lora_path:
            model = PeftModel.from_pretrained(model, lora_path).eval()
            self.logger.info("[LLM] PEFT adapter attached: %s (%s base)", lora_path, quant_label)

        return tokenizer, model

    @staticmethod
    def _tokenize_prompt(tokenizer, prompt, device) -> dict:
        """Tokenize prompt into input_ids tensor.

        Uses apply_chat_template when available to avoid BOS duplication;
        falls back to manual concatenation.
        """
        # messages list: try chat template
        if isinstance(prompt, list):
            if hasattr(tokenizer, "apply_chat_template"):
                input_ids = tokenizer.apply_chat_template(
                    prompt,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            else:
                text = "".join(f"{m.get('role', 'user')}: {m.get('content', '')}\n" for m in prompt)
                return tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        else:
            # Plain text prompt
            return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)

        # apply_chat_template(tokenize=True) may return BatchEncoding or raw list
        if hasattr(input_ids, "input_ids"):
            input_ids = input_ids["input_ids"]
        return {"input_ids": torch.tensor([input_ids], device=device)}

    # --- transformers main entry ---

    def _call_transformers(self, prompt, temperature, max_tokens, _stop) -> str:
        """Local transformers + optional PEFT inference (no vLLM service)."""

        # Parse environment variables and cache model
        base_model_path = os.getenv("TRANSFORMERS_BASE_MODEL", self.model)
        lora_path = os.getenv("TRANSFORMERS_LORA_PATH", "").strip() or None
        load_in_4bit = os.getenv("TRANSFORMERS_LOAD_IN_4BIT", "").strip().lower() in ("1", "true", "yes")
        cache_key = f"{base_model_path}::{lora_path or 'none'}::4bit={load_in_4bit}"

        if cache_key not in self._tf_cache:
            self._tf_cache[cache_key] = self._load_transformers_model(
                base_model_path, lora_path, load_in_4bit
            )
        tokenizer, model = self._tf_cache[cache_key]

        # Tokenize
        device = model.device if hasattr(model, "device") else next(model.parameters()).device
        inputs = self._tokenize_prompt(tokenizer, prompt, device)

        # Generate
        generate_kwargs = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.eos_token_id,
            "generator": torch.Generator(device=device).manual_seed(42),
        }
        if temperature > 0:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = 0.95

        with torch.no_grad():
            outputs = model.generate(**inputs, **generate_kwargs)

        completion_ids = outputs[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(completion_ids, skip_special_tokens=True)

    def _call_transformers_server(self, prompt, temperature, max_tokens, stop) -> str:
        """Call transformers inference via local FastAPI service (multi-threaded + batching)."""
        client = OpenAI(
            api_key="EMPTY",
            base_url=os.getenv("TRANSFORMERS_SERVER_URL", "http://localhost:8100/v1"),
        )
        request_kwargs = {
            "model": self.model,
            "messages": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stop": stop,
            "seed": 42,
        }
        # Qwen: disable thinking mode
        if "qwen" in self.model.lower():
            request_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }

        self.logger.info(
            "[LLM] transformers_server request model=%s messages=%d max_tokens=%s",
            self.model,
            len(prompt) if isinstance(prompt, list) else 0,
            max_tokens,
        )

        response = client.chat.completions.create(**request_kwargs)
        return response.choices[0].message.content