#!/usr/bin/env python3
"""Reproducible QLoRA SFT Training — pure HuggingFace + PEFT, no unsloth.

Guarantees identical results across runs with the same seed and data by:
1. Standard HF model loading (no unsloth fused CUDA kernels)
2. Standard PEFT LoRA (no patched QKV/O/MLP layers)
3. Standard gradient checkpointing (preserves RNG state)
4. adamw_torch optimizer (32-bit, deterministic)
5. torch.use_deterministic_algorithms(True) + CUBLAS_WORKSPACE_CONFIG
6. Assistant-only loss via label masking (replaces unsloth's train_on_responses_only)

Supports both pure LM and VLM models (Ministral3, etc.) via auto model class
resolution — VLM models use ForConditionalGeneration, pure LM use ForCausalLM.
"""

from __future__ import annotations

import argparse
import os
import json
import logging
from datetime import datetime
from pathlib import Path

import importlib

import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTConfig, SFTTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Model Registry ---

MODELS = {
    "llama8b":      "meta-llama/Llama-3.1-8B-Instruct",
    "qwen7b":       "Qwen/Qwen2.5-7B-Instruct",
    "qwen14b":      "Qwen/Qwen2.5-14B-Instruct",
    "ministral14b": "mistralai/Ministral-3-14B-Instruct-2512",
}

LOCAL_PATHS = {
    "llama8b":      "models/Llama-3.1-8B-Instruct",
    "qwen7b":       "models/Qwen2.5-7B-Instruct",
    "qwen14b":      "models/Qwen2.5-14B-Instruct",
    "ministral14b": "models/Ministral-3-14B-Instruct-2512-BF16",
}

# VLM models need specialized classes (AutoModelForCausalLM drops vision components).
# Keys are matched against model path (lowercase).
_VLM_MODEL_CLASSES = {
    "ministral": ("transformers", "Mistral3ForConditionalGeneration"),
}


def _resolve_model_class(model_path: str):
    """Select the correct model class based on model path.

    VLM models (ForConditionalGeneration) must use their dedicated class,
    otherwise AutoModelForCausalLM strips the vision components and degrades
    to a base text-only model.
    """
    path_lower = model_path.lower()
    for key, (module_name, class_name) in _VLM_MODEL_CLASSES.items():
        if key in path_lower:
            module = importlib.import_module(module_name)
            return getattr(module, class_name)
    return AutoModelForCausalLM

# Chat template markers for assistant-only loss masking
TEMPLATE_MARKERS = {
    "llama": {
        "instruction_part": "<|start_header_id|>user<|end_header_id|>\n\n",
        "response_part":    "<|start_header_id|>assistant<|end_header_id|>\n\n",
    },
    "qwen": {
        "instruction_part": "<|im_start|>user\n",
        "response_part":    "<|im_start|>assistant\n",
    },
    "ministral": {
        "instruction_part": "[INST]",
        "response_part":    "[/INST]",
    },
}

TEMPLATE_MAP = {
    "llama8b":      "llama",
    "qwen7b":       "qwen",
    "qwen14b":      "qwen",
    "ministral14b": "ministral",
}

# LoRA target modules
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


# --- Callback: training log to JSON ---

class TrainingLogCallback(TrainerCallback):
    def __init__(self, log_file_path: Path):
        self.log_file_path = log_file_path
        self.logs = []

    def on_step_end(self, args, state, control, **kwargs):
        self.logs.append({
            "step": state.global_step,
            "epoch": state.epoch,
            "timestamp": datetime.now().isoformat(),
        })
        if state.global_step % 10 == 0:
            self._save()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and self.logs:
            self.logs[-1].update({
                "loss": logs.get("loss"),
                "learning_rate": logs.get("learning_rate"),
                "grad_norm": logs.get("grad_norm"),
            })
            self._save()

    def on_train_end(self, args, state, control, **kwargs):
        self._save()
        logger.info(f"Training logs saved to: {self.log_file_path}")

    def _save(self):
        self.log_file_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_file_path.open("w") as f:
            json.dump(self.logs, f, indent=2)


# --- Assistant-only label masking ---
# Replaces unsloth's train_on_responses_only with a simple .map() that sets
# labels to -100 for everything outside assistant turns.


def build_responses_only_mapper(tokenizer, instruction_part, response_part, max_length):
    """
    Build a map function that creates label masks for assistant-only training.

    This replaces unsloth's train_on_responses_only. We tokenize the markers
    to get their token ID sequences, then scan input_ids to find and unmask
    assistant regions.

    Returns a callable suitable for dataset.map(batched=True).
    """
    # Tokenize markers to get their token ID sequences
    # Use add_special_tokens=False to get clean marker tokens
    instr_ids = tokenizer.encode(instruction_part, add_special_tokens=False)
    resp_ids = tokenizer.encode(response_part, add_special_tokens=False)

    logger.info(f"Instruction marker tokens ({len(instr_ids)}): {instr_ids}")
    logger.info(f"Response marker tokens ({len(resp_ids)}): {resp_ids}")

    def _mapper(examples):
        all_input_ids = examples["input_ids"]
        all_labels = []

        for input_ids in all_input_ids:
            n = len(input_ids)
            labels = [-100] * n
            i = 0
            while i < n:
                # Check for response_part match
                if i + len(resp_ids) <= n and input_ids[i:i + len(resp_ids)] == resp_ids:
                    # Start of assistant turn — unmask from here
                    start = i
                    i += len(resp_ids)
                    # Continue until next instruction_part or end of sequence
                    while i < n:
                        if i + len(instr_ids) <= n and input_ids[i:i + len(instr_ids)] == instr_ids:
                            break
                        i += 1
                    # Unmask the entire assistant region (including marker)
                    for j in range(start, i):
                        labels[j] = input_ids[j]
                else:
                    i += 1

            all_labels.append(labels)

        return {"labels": all_labels}

    return _mapper


# --- Diagnostic helper ---

def run_diagnostic(trainer, tokenizer, messages, output_path, sample_idx=0):
    """Dump one sample's text, loss mask, and train/inference consistency to file.

    Checks:
    1. Chat template rendering
    2. Manual tokenize vs SFTTrainer internal input_ids
    3. Full loss mask (which tokens have loss)
    4. Training vs inference tokenization consistency
    """
    _tok = getattr(tokenizer, "tokenizer", tokenizer)

    train_ds = trainer.train_dataset
    sample = train_ds[sample_idx]
    lines = []

    # 1. Get text via apply_chat_template
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    lines.append("=" * 60)
    lines.append(f"DIAGNOSTIC: Sample idx={sample_idx}, text (first 500 chars)")
    lines.append(repr(text[:500]))
    lines.append("=" * 60)

    # 2. Manual tokenize (what inference does)
    manual_ids = _tok(text, add_special_tokens=False)["input_ids"]
    lines.append(f"Manual tokenize: {len(manual_ids)} tokens")
    lines.append("First 20 tokens:")
    for i, tid in enumerate(manual_ids[:20]):
        lines.append(f"  [{i}] {tid} -> {repr(_tok.decode([tid]))}")

    # 3. SFTTrainer internal input_ids (what model actually sees during training)
    diag_input_ids = sample.get("input_ids")
    diag_labels = sample.get("labels")

    if diag_input_ids is None and hasattr(trainer, "data_collator"):
        try:
            batch = trainer.data_collator([sample])
            diag_input_ids = batch["input_ids"][0].tolist()
            diag_labels = batch["labels"][0].tolist()
        except Exception as e:
            lines.append(f"\nFailed to get input_ids via collator: {e}")

    if diag_input_ids is not None:
        lines.append(f"\nSFTTrainer internal: {len(diag_input_ids)} tokens")

        # Diff between manual and internal
        if len(manual_ids) != len(diag_input_ids):
            lines.append(f"Diff = {len(diag_input_ids) - len(manual_ids)} token(s)")
            min_len = min(len(manual_ids), len(diag_input_ids))
            for i in range(min_len):
                if manual_ids[i] != diag_input_ids[i]:
                    lines.append(f"  First diff at pos {i}: manual={manual_ids[i]}({repr(_tok.decode([manual_ids[i]]))}) internal={diag_input_ids[i]}({repr(_tok.decode([diag_input_ids[i]]))})")
                    break
            else:
                if len(diag_input_ids) > len(manual_ids):
                    extra = diag_input_ids[len(manual_ids):]
                    lines.append("  Extra tokens at the end:")
                    for i, tid in enumerate(extra):
                        lines.append(f"    pos {len(manual_ids)+i}: id={tid} -> {repr(_tok.decode([tid]))}")
                elif len(manual_ids) > len(diag_input_ids):
                    extra = manual_ids[len(diag_input_ids):]
                    lines.append("  Manual has extra tokens at the end:")
                    for i, tid in enumerate(extra):
                        lines.append(f"    pos {len(diag_input_ids)+i}: id={tid} -> {repr(_tok.decode([tid]))}")
        else:
            lines.append("Token count matches manual tokenize")

        # 4. Loss mask
        if diag_labels is not None:
            loss_positions = [i for i, l in enumerate(diag_labels) if l != -100]
            lines.append(f"\nLoss mask: {len(loss_positions)}/{len(diag_input_ids)} tokens have loss (not -100)")
            lines.append("Full loss mask over entire message:")
            for i, (tid, lab) in enumerate(zip(diag_input_ids, diag_labels)):
                marker = "Y" if lab != -100 else "N"
                tok_str = repr(_tok.decode([tid]))
                lines.append(f"  [{i:>4}] {marker} id={tid:<7} label={lab:<7} {tok_str}")
    else:
        lines.append("\nNo input_ids found in trainer.train_dataset sample")

    # 5. Inference path
    infer_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    infer_ids = _tok(infer_text, add_special_tokens=False)["input_ids"]
    lines.append(f"\nInference path: {len(infer_ids)} tokens")
    lines.append("First 20 inference tokens:")
    for i, tid in enumerate(infer_ids[:20]):
        lines.append(f"  [{i}] {tid} -> {repr(_tok.decode([tid]))}")

    # 6. Consistency check: training (SFTTrainer internal) vs inference
    if diag_input_ids is not None:
        train_ids = diag_input_ids
        prefix_len = min(len(train_ids), len(infer_ids))
        if train_ids[:prefix_len] == infer_ids[:prefix_len]:
            lines.append("\nTraining and inference token prefixes are CONSISTENT")
        else:
            lines.append("\nTraining and inference token prefixes DIFFER!")
            for i in range(prefix_len):
                if train_ids[i] != infer_ids[i]:
                    lines.append(f"  First diff at pos {i}: train={train_ids[i]}({repr(_tok.decode([train_ids[i]]))}) infer={infer_ids[i]}({repr(_tok.decode([infer_ids[i]]))})")
                    break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Diagnostic saved to {output_path}")


# --- Args ---

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible QLoRA SFT Training (standard HF+PEFT, no unsloth)"
    )

    # Data and Model
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--model", type=str, default=None,
                        help=f"Shortcut name: {list(MODELS.keys())}")
    parser.add_argument("--model-name", type=str, default=None,
                        help="Full HuggingFace model ID or local path (overrides --model)")
    parser.add_argument("--output-dir", type=Path, required=True)

    # Sequence / epochs
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=10)

    # Batch
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)

    # LoRA
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0)

    # Logging / save
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3407)

    # Determinism
    parser.add_argument("--no-deterministic", action="store_true",
                        help="Disable torch deterministic mode (faster but non-reproducible)")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")

    return parser.parse_args()


# --- Main ---

def main() -> None:
    args = parse_args()

    # --- Set seeds + deterministic mode ---
    if not args.no_deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # set_seed with deterministic=True sets: random, numpy, torch, cuda,
        # and calls torch.use_deterministic_algorithms(True)
        set_seed(args.seed, deterministic=True)
        logger.info("Deterministic mode ENABLED (CUBLAS_WORKSPACE_CONFIG=:4096:8)")
    else:
        set_seed(args.seed)
        logger.warning("Deterministic mode DISABLED — results may vary across runs")

    # Timestamped output dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(str(args.output_dir) + f"_{timestamp}")
    logger.info(f"Output directory: {output_dir}")

    # --- Resolve model path & config ---
    if args.model_name:
        model_name = args.model_name
        model_key = None
        template_key = None
    else:
        model_key = args.model
        model_name = LOCAL_PATHS.get(model_key) or MODELS[model_key]
        if not Path(model_name).exists():
            model_name = MODELS[model_key]
            logger.info(f"Local path not found, using HF: {model_name}")
        else:
            logger.info(f"Using local model: {model_name}")
        template_key = TEMPLATE_MAP.get(model_key)

    logger.info(f"Model: {model_name}, Template: {template_key}")

    # --- Load tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Load model with BitsAndBytes (QLoRA) ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model_cls = _resolve_model_class(model_name)
    logger.info(f"Using model class: {model_cls.__name__}")

    model = model_cls.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False  # Required for gradient checkpointing

    logger.info(f"Model loaded: {model.__class__.__name__}")

    # --- Attach LoRA adapters (standard PEFT) ---
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- Load data ---
    train_dataset = load_dataset("json", data_files=str(args.data_path), split="train")
    logger.info(f"Loaded {len(train_dataset)} samples from {args.data_path}")

    # --- Format data: messages -> text, then tokenize ---
    def formatting_prompts_func(examples):
        convos = examples["messages"]
        texts = [
            tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
            for convo in convos
        ]
        all_input_ids = [
            tokenizer(text, add_special_tokens=False, truncation=True,
                      max_length=args.max_length)["input_ids"]
            for text in texts
        ]
        return {"text": texts, "input_ids": all_input_ids}

    train_dataset = train_dataset.map(formatting_prompts_func, batched=True)
    logger.info(f"Formatted {len(train_dataset)} samples with chat template")

    # --- Apply assistant-only label masking ---
    if template_key:
        markers = TEMPLATE_MARKERS[template_key]
        mask_fn = build_responses_only_mapper(
            tokenizer,
            instruction_part=markers["instruction_part"],
            response_part=markers["response_part"],
            max_length=args.max_length,
        )
        train_dataset = train_dataset.map(mask_fn, batched=True)

        # Filter out samples where all labels are -100 (truncation cut off response)
        n_before = len(train_dataset)
        train_dataset = train_dataset.filter(
            lambda x: any(l != -100 for l in x["labels"])
        )
        n_removed = n_before - len(train_dataset)
        if n_removed > 0:
            logger.warning(
                f"Removed {n_removed}/{n_before} samples where all labels were -100 "
                f"(response truncated past max_length={args.max_length})"
            )

        # Verify masking on one sample
        sample = train_dataset[0]
        n_valid = sum(1 for l in sample["labels"] if l != -100)
        n_total = len(sample["labels"])
        logger.info(f"Label masking verified: {n_valid}/{n_total} tokens have loss")
    else:
        logger.warning("No template_key — training on full sequence (no assistant mask)")

    # --- Build trainer ---
    log_callback = TrainingLogCallback(output_dir / "training_logs.json")

    use_gradient_checkpointing = not args.no_gradient_checkpointing

    # If gradient checkpointing is enabled, enable it on the model
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        args=SFTConfig(
            output_dir=str(output_dir),
            max_length=args.max_length,
            num_train_epochs=args.num_train_epochs,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_steps=args.warmup_steps,
            learning_rate=args.learning_rate,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            save_total_limit=2,
            lr_scheduler_type="cosine",
            optim="adamw_torch",  # 32-bit optimizer — deterministic
            seed=args.seed,
            bf16=True,
            dataset_num_proc=1,
            packing=False,
            padding_free=False,
            gradient_checkpointing=use_gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        ),
        callbacks=[log_callback],
    )

    # --- Run diagnostic on sample idx=200 ---
    run_diagnostic(
        trainer, tokenizer,
        messages=train_dataset[200]["messages"],
        output_path=output_dir / "diagnostic_sample.txt",
        sample_idx=200,
    )

    # --- Train ---
    logger.info("Starting training...")
    logger.info(f"Effective batch size: {args.per_device_train_batch_size * args.gradient_accumulation_steps}")
    logger.info(f"LoRA config: r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}")
    logger.info(f"Optimizer: adamw_torch (32-bit, deterministic)")
    logger.info(f"Gradient checkpointing: {use_gradient_checkpointing}")
    logger.info(f"Deterministic CUDA: {not args.no_deterministic}")
    trainer.train()

    # --- Save ---
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    hyperparams = {
        "framework": "standard_hf_peft",
        "model": args.model or "custom",
        "model_name": model_name,
        "load_in_4bit": True,
        "training": {
            "num_train_epochs": args.num_train_epochs,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.per_device_train_batch_size * args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "optim": "adamw_torch",
            "seed": args.seed,
            "bf16": True,
            "assistant_only_loss": True,
            "deterministic_mode": not args.no_deterministic,
            "gradient_checkpointing": use_gradient_checkpointing,
        },
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": LORA_TARGET_MODULES,
        },
        "data": {
            "data_path": str(args.data_path),
            "max_length": args.max_length,
            "num_training_samples": len(train_dataset),
        },
    }
    with (output_dir / "training_hyperparameters.json").open("w", encoding="utf-8") as f:
        json.dump(hyperparams, f, indent=2, ensure_ascii=False)

    logger.info(f"Training completed. Model saved to {output_dir}")


if __name__ == "__main__":
    main()
