#!/bin/bash
# --- MMLU Capability Evaluation ---
#
# Format: "name|base_model|lora_path|load_4bit"
#   lora_path empty = base model; non-empty = QLoRA model
#   load_4bit: 1 = NF4 quantized loading (required for QLoRA), 0 = bf16
#
# Results saved to results/mmlu/
#
# Usage: uncomment the lines you want to run, then bash bash/eval_mmlu.sh

set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)"

export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

NUM_FEWSHOT=5
OUTPUT_DIR="./results/mmlu"

# --- Base models ---
BASE=(
    # "Llama-3.1-8B-Instruct|./models/Llama-3.1-8B-Instruct||0"
    # "Ministral-3-14B-Instruct|./models/Ministral-3-14B-Instruct-2512-BF16||0"
    # "Qwen2.5-7B-Instruct|./models/Qwen2.5-7B-Instruct||0"
    # "Qwen2.5-14B-Instruct|./models/Qwen2.5-14B-Instruct||0"
)

# --- QLoRA models ---
QLORA=(
    # "llama3.1-8b-qlora|./models/Llama-3.1-8B-Instruct|./sft/output/llama3.1-8b-qlora_|1"
    # "qwen2.5-7b-qlora|./models/Qwen2.5-7B-Instruct|./sft/output/qwen2.5-7b-qlora_|1"
    # "qwen2.5-14b-qlora|./models/Qwen2.5-14B-Instruct|./sft/output/qwen2.5-14b-qlora_|1"
    # "ministral3-14b-qlora|./models/Ministral-3-14B-Instruct-2512-BF16|./sft/output/ministral3-14b-qlora_|1"
)

mkdir -p "$OUTPUT_DIR"

for entry in "${BASE[@]}" "${QLORA[@]}"; do
    IFS='|' read -r name base_model lora_path load_4bit <<< "$entry"

    timestamp=$(date +%Y%m%d_%H%M%S)
    result_prefix="${OUTPUT_DIR}/${timestamp}_${name}"

    echo "========== MMLU: $name =========="
    echo "  base: $base_model"
    echo "  lora: ${lora_path:-none}"
    echo "  4bit: $load_4bit"

    py_args=(--name "$name" --base-model "$base_model"
             --num-fewshot $NUM_FEWSHOT --batch-size auto
             --output "${result_prefix}.json")
    if [ -n "$lora_path" ]; then
        py_args+=(--lora-path "$lora_path")
    fi
    if [ "$load_4bit" = "1" ]; then
        py_args+=(--load-4bit)
    fi
    python3 eval/run_mmlu.py "${py_args[@]}"

    echo "[MMLU] $name done -> ${result_prefix}.json"
done
