"""
lm_eval Python API wrapper.

Usage:
    python eval/run_mmlu.py --base-model ./models/Llama-3.1-8B-Instruct --lora-path ./sft/output/xxx --load-4bit
    python eval/run_mmlu.py --base-model ./models/Llama-3.1-8B-Instruct  # base model
"""

import argparse
import json
import os

import importlib

import torch
from transformers import BitsAndBytesConfig

# --- Monkey-patch: make lm_eval convert load_in_4bit to BitsAndBytesConfig ---

from lm_eval.models import huggingface as _hf

# --- VLM model class mapping (consistent with llm_server.py) ---

_VLM_MODEL_CLASSES = {
    "ministral": ("transformers", "Mistral3ForConditionalGeneration")
}


def _resolve_model_class(model_path: str):
    path_lower = model_path.lower()
    for key, (module_name, class_name) in _VLM_MODEL_CLASSES.items():
        if key in path_lower:
            module = importlib.import_module(module_name)
            return getattr(module, class_name)
    return None


_orig_create_model = _hf.HFLM._create_model


def _patched_create_model(self, **kwargs):
    # 1) Extract 4bit-related params from kwargs / model_kwargs
    mk = {}
    for k in list(kwargs):
        if k.startswith("load_in_4bit") or k.startswith("bnb_4bit"):
            mk[k] = kwargs.pop(k)
    model_kwargs = kwargs.get("model_kwargs") or {}
    for k in list(model_kwargs):
        if k.startswith("load_in_4bit") or k.startswith("bnb_4bit"):
            mk[k] = model_kwargs.pop(k)
    if not model_kwargs:
        kwargs.pop("model_kwargs", None)

    if mk.get("load_in_4bit"):
        compute = mk.get("bnb_4bit_compute_dtype", torch.bfloat16)
        if isinstance(compute, str):
            compute = getattr(torch, compute)
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=mk.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute,
            bnb_4bit_use_double_quant=mk.get("bnb_4bit_use_double_quant", True),
        )

    # 2) Parse special model classes (Ministral3 etc. not supported by AutoModelForCausalLM)
    pretrained = kwargs.get("pretrained", "")
    model_cls = _resolve_model_class(pretrained)
    if model_cls is not None:
        self.AUTO_MODEL_CLASS = model_cls

    result = _orig_create_model(self, **kwargs)

    # 3) Prevent lm_eval's tie_weights() from overwriting lm_head weights
    #    from_pretrained's internal tie_weights(missing_keys=...) detects
    #    lm_head and embed_tokens differ, skips tying, and removes
    #    mapping from all_tied_weights_keys; but lm_eval's HFLM.__init__
    #    additionally calls tie_weights() without missing_keys, recompute_mapping=True
    #    regenerates mapping from config and forces overwrite.
    #    Fix: detect if all_tied_weights_keys has been cleared by from_pretrained
    #    (meaning lm_head != embed_tokens in checkpoint), set config's
    #    tie_word_embeddings to False, subsequent tie_weights won't overwrite.
    model = self._model
    if hasattr(model, "config") and getattr(model.config, "tie_word_embeddings", False):
        if not getattr(model, "all_tied_weights_keys", None):
            model.config.tie_word_embeddings = False

    return result


_hf.HFLM._create_model = _patched_create_model

# --- Main flow ---

import lm_eval


def main():
    parser = argparse.ArgumentParser(description="MMLU eval via lm_eval API (with 4bit fix)")
    parser.add_argument("--name", type=str, required=True, help="Model name for output")
    parser.add_argument("--base-model", type=str, required=True, help="Base model path")
    parser.add_argument("--lora-path", type=str, default=None, help="LoRA adapter path")
    parser.add_argument("--load-4bit", action="store_true", help="Load base model in 4bit (QLoRA)")
    parser.add_argument("--num-fewshot", type=int, default=5)
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    # Build model_args dict
    model_args = {
        "pretrained": args.base_model,
        "dtype": "bfloat16",
        "trust_remote_code": True,
    }
    if args.lora_path:
        model_args["peft"] = args.lora_path
    if args.load_4bit:
        model_args["load_in_4bit"] = True

    print(f"[run_mmlu] name={args.name} base={args.base_model} "
          f"lora={args.lora_path} 4bit={args.load_4bit}")

    result = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=["mmlu"],
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
    )

    # Save summary only, no per-question details
    summary = {
        "model": args.name,
        "base_model": args.base_model,
        "lora_path": args.lora_path,
        "load_4bit": args.load_4bit,
        "num_fewshot": args.num_fewshot,
    }
    if "results" in result:
        for task_name, metrics in result["results"].items():
            summary[task_name] = metrics
    if "configs" in result:
        summary["configs"] = result["configs"]

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"[run_mmlu] Results saved to {args.output}")

    # Print summary
    mmlu = summary.get("mmlu", {})
    acc = mmlu.get("acc,none")
    print(f"[run_mmlu] MMLU overall: {acc:.4f}")


if __name__ == "__main__":
    main()
