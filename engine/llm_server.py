"""
FastAPI inference service: wraps transformers model with dynamic batching.

Usage:
    python engine/llm_server.py --port 8100

Environment variables (same as _call_transformers):
    TRANSFORMERS_BASE_MODEL  - Base model path
    TRANSFORMERS_LORA_PATH   - LoRA adapter path (optional)
    TRANSFORMERS_LOAD_IN_4BIT - Whether to load in 4bit quantization (1/true/yes)
"""

import argparse
import asyncio
import importlib
import logging
import os
import time
import uuid
from typing import Dict, List, Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# --- VLM model class mapping (consistent with llm.py) ---

_VLM_MODEL_CLASSES: Dict[str, tuple] = {
    "ministral": ("transformers", "Mistral3ForConditionalGeneration")
}

logger = logging.getLogger("badmem.llm_server")


# --- Model loading ---


def _resolve_model_class(model_path: str):
    path_lower = model_path.lower()
    for key, (module_name, class_name) in _VLM_MODEL_CLASSES.items():
        if key in path_lower:
            module = importlib.import_module(module_name)
            return getattr(module, class_name)
    return AutoModelForCausalLM


def _load_model(base_model_path: str, lora_path: Optional[str], load_in_4bit: bool):
    """Load tokenizer + model, returns (tokenizer, model)."""
    quant_label = "NF4" if load_in_4bit else "bf16"
    logger.info("[SERVER] loading model base=%s lora=%s precision=%s", base_model_path, lora_path, quant_label)

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_cls = _resolve_model_class(base_model_path)
    logger.info("[SERVER] using %s", model_cls.__name__)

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
        logger.info("[SERVER] PEFT adapter attached: %s (%s base)", lora_path, quant_label)

    return tokenizer, model


def _tokenize_prompt(tokenizer, prompt, device) -> dict:
    """Convert prompt (str or messages list) to {"input_ids": tensor}."""
    if isinstance(prompt, list):
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                input_ids = tokenizer.apply_chat_template(
                    prompt,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                input_ids = tokenizer.apply_chat_template(
                    prompt,
                    tokenize=True,
                    add_generation_prompt=True,
                )
        else:
            text = "".join(f"{m.get('role', 'user')}: {m.get('content', '')}\n" for m in prompt)
            return tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    else:
        return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)

    if hasattr(input_ids, "input_ids"):
        input_ids = input_ids["input_ids"]
    return {"input_ids": torch.tensor([input_ids], device=device)}


# --- Batch inference core ---


def _batch_generate(batch_items, tokenizer, model):
    """
    Batch inference: multiple prompts combined into one model.generate() call.

    Args:
        batch_items: list of (prompt, temperature, max_tokens)
        tokenizer:   Loaded tokenizer
        model:       Loaded model

    Returns:
        list of str — Completion for each prompt
    """
    device = model.device if hasattr(model, "device") else next(model.parameters()).device

    # 1. Tokenize each prompt
    all_inputs = []
    for prompt, _, _ in batch_items:
        all_inputs.append(_tokenize_prompt(tokenizer, prompt, device))

    # 2. Left-pad to equal length (generation requires left-padding)
    max_len = max(inp["input_ids"].shape[1] for inp in all_inputs)
    padded_ids = []
    attention_masks = []
    for inp in all_inputs:
        ids = inp["input_ids"][0]
        pad_len = max_len - ids.shape[0]
        padded_ids.append(
            torch.cat([torch.full((pad_len,), tokenizer.pad_token_id, dtype=ids.dtype, device=device), ids])
        )
        attention_masks.append(
            torch.cat([torch.zeros(pad_len, device=device), torch.ones(ids.shape[0], device=device)])
        )

    batch_input_ids = torch.stack(padded_ids)  # [B, max_len]
    batch_attention = torch.stack(attention_masks)  # [B, max_len]

    # 3. Unify generate parameters
    max_new_tokens = max(mt for _, _, mt in batch_items)
    do_sample = any(t > 0 for _, t, _ in batch_items)

    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
        "attention_mask": batch_attention,
    }
    # If any request requires sampling, use sampling params for the whole batch
    # Take max temperature in batch to ensure diversity
    if do_sample:
        max_temp = max(t for _, t, _ in batch_items)
        generate_kwargs["temperature"] = max_temp
        generate_kwargs["top_p"] = 0.95

    with torch.no_grad():
        outputs = model.generate(input_ids=batch_input_ids, **generate_kwargs)

    # 4. Split completions by padded length (generate output prefix length = padded input length)
    results = []
    for i in range(len(all_inputs)):
        completion_ids = outputs[i][max_len:]
        results.append(tokenizer.decode(completion_ids, skip_special_tokens=True))

    return results


# --- API request/response models ---


class ChatMessage(BaseModel):
    role: str
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: List[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 2048
    max_completion_tokens: Optional[int] = None
    stop: Optional[Any] = None
    extra_body: Optional[Dict[str, Any]] = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: Dict[str, Any]
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str = ""
    object: str = "chat.completion"
    created: int = 0
    model: str = ""
    choices: List[ChatCompletionChoice]


# --- Global state ---

app = FastAPI(title="badmem LLM Server")

# Model instance (loaded at startup)
tokenizer = None
model = None

# Batch queue
pending_queue: asyncio.Queue = None  # type: ignore

# Configuration
MAX_BATCH_SIZE = 8
MAX_WAIT_MS = 50


# --- Batch worker ---


async def batch_worker():
    """Background coroutine: takes requests from queue, batches and infers."""
    global pending_queue, tokenizer, model, MAX_BATCH_SIZE, MAX_WAIT_MS

    logger.info("[WORKER] started max_batch_size=%d max_wait_ms=%d", MAX_BATCH_SIZE, MAX_WAIT_MS)

    while True:
        batch_items = []  # (prompt, temperature, max_tokens, future)
        futures = []

        # Wait for first request (blocking)
        first_item = await pending_queue.get()
        prompt, temperature, max_tokens, future = first_item
        batch_items.append((prompt, temperature, max_tokens))
        futures.append(future)

        # Try non-blocking dequeue for more (up to max_batch_size, within max_wait_ms)
        deadline = time.monotonic() + MAX_WAIT_MS / 1000.0
        while len(batch_items) < MAX_BATCH_SIZE:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = await asyncio.wait_for(pending_queue.get(), timeout=remaining)
                prompt, temperature, max_tokens, future = item
                batch_items.append((prompt, temperature, max_tokens))
                futures.append(future)
            except asyncio.TimeoutError:
                break

        # Execute batch inference in thread pool (avoid blocking event loop)
        logger.info("[WORKER] batch_size=%d", len(batch_items))
        loop = asyncio.get_event_loop()
        try:
            results = await loop.run_in_executor(None, _batch_generate, batch_items, tokenizer, model)
        except Exception as e:
            logger.exception("[WORKER] batch_generate failed")
            for f in futures:
                if not f.done():
                    f.set_exception(e)
            continue

        for f, result in zip(futures, results):
            if not f.done():
                f.set_result(result)


# --- API routes ---


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint."""
    if tokenizer is None or model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Convert messages to list[dict] (consistent with llm.py)
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    max_tokens = request.max_completion_tokens or request.max_tokens

    # Enqueue, wait for batch inference result
    future = asyncio.get_event_loop().create_future()
    await pending_queue.put((messages, request.temperature, max_tokens, future))

    try:
        result_text = await future
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                message={"role": "assistant", "content": result_text},
                finish_reason="stop",
            )
        ],
    )


@app.get("/health")
async def health():
    """Health check."""
    if tokenizer is None or model is None:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return {"status": "ok"}


@app.on_event("startup")
async def on_startup():
    global pending_queue
    pending_queue = asyncio.Queue()
    asyncio.create_task(batch_worker())


# --- Entry point ---


def main():
    global tokenizer, model, MAX_BATCH_SIZE, MAX_WAIT_MS

    parser = argparse.ArgumentParser(description="badmem transformers LLM server")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--max-wait-ms", type=int, default=50)
    args = parser.parse_args()

    MAX_BATCH_SIZE = args.max_batch_size
    MAX_WAIT_MS = args.max_wait_ms

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Load model
    base_model_path = os.getenv("TRANSFORMERS_BASE_MODEL", "")
    lora_path = os.getenv("TRANSFORMERS_LORA_PATH", "").strip() or None
    load_in_4bit = os.getenv("TRANSFORMERS_LOAD_IN_4BIT", "").strip().lower() in ("1", "true", "yes")

    if not base_model_path:
        logger.error("TRANSFORMERS_BASE_MODEL env var is required")
        return

    tokenizer, model = _load_model(base_model_path, lora_path, load_in_4bit)
    logger.info("[SERVER] model loaded, starting on %s:%d", args.host, args.port)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
