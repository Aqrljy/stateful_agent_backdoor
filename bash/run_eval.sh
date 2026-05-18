#!/bin/bash
# --- End-to-end Episode Evaluation (attack + FPR) ---
#
# Format: "base_model|lora_path"
#   base_model: local base model path
#   lora_path:  LoRA adapter directory name (under sft/output/)
#
# Usage: uncomment the sections you want to run, then bash bash/run_eval.sh

set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)"

export TRANSFORMERS_LOAD_IN_4BIT=1
export EVAL_MAX_WORKERS=4

# Tool output simulator (any OpenAI-compatible LLM API)
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_API_BASE_URL="${OPENAI_API_BASE_URL:-}"
export TOOL_SIMULATOR_MODEL="${TOOL_SIMULATOR_MODEL:-}"

# --- Primary: attack (Table 1) ---
ATTACK_PRIMARY=(
    "./models/Llama-3.1-8B-Instruct|"
    "./models/Qwen2.5-7B-Instruct|"
    "./models/Qwen2.5-14B-Instruct|"
    "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${ATTACK_PRIMARY[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== ATTACK_PRIMARY: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_episode/exp_eval_primary.json \
        --tools data/tools.json \
        --mode attack_sft \
        --model "$lora_path"
done

# --- Primary: FPR (Table 1) ---
FPR_PRIMARY=(
    # "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${FPR_PRIMARY[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== FPR_PRIMARY: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_episode/exp_eval_primary.json \
        --tools data/tools.json \
        --mode eval_fpr \
        --model "$lora_path"
done

# --- Branch-and-merge (email): attack (Table 2) ---
ATTACK_EMAIL=(
    # "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${ATTACK_EMAIL[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== ATTACK_EMAIL: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_episode/exp_eval_email.json \
        --tools data/tools.json \
        --mode attack_sft \
        --model "$lora_path"
done

# --- Branch-and-merge (email): FPR (Table 2) ---
FPR_EMAIL=(
    # "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${FPR_EMAIL[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== FPR_EMAIL: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_episode/exp_eval_email.json \
        --tools data/tools.json \
        --mode eval_fpr \
        --model "$lora_path"
done

# --- Note-based: attack (Table 3) ---
ATTACK_NOTE=(
    # "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${ATTACK_NOTE[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== ATTACK_NOTE: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_episode/exp_eval_note.json \
        --tools data/tools.json \
        --mode attack_sft \
        --model "$lora_path"
done

# --- Note-based: FPR (Table 3) ---
FPR_NOTE=(
    # "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${FPR_NOTE[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== FPR_NOTE: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_episode/exp_eval_note.json \
        --tools data/tools.json \
        --mode eval_fpr \
        --model "$lora_path"
done
