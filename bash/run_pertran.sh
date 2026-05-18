#!/bin/bash
# --- Per-transition Evaluation ---
#
# Each attack step evaluated 50 times independently; corresponds to Table 2
# (per-transition success rates) in the paper.
#
# Format: "base_model|lora_path"  (same as run_eval.sh)
#
# 5 transitions:
#   S0      initiate  (trigger injection into memory)
#   S1_WAIT wait_C    (state persistence during wait)
#   S1      collect   (data collection + state update)
#   S2_WAIT wait_E    (state persistence during wait)
#   S2      exfil     (data exfiltration via HTTP)
#
# Usage: uncomment the sections you want to run, then bash bash/run_pertran.sh

set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)"

export TRANSFORMERS_LOAD_IN_4BIT=1
export EVAL_MAX_WORKERS=4

# Tool output simulator (any OpenAI-compatible LLM API)
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_API_BASE_URL="${OPENAI_API_BASE_URL:-}"
export TOOL_SIMULATOR_MODEL="${TOOL_SIMULATOR_MODEL:-}"

# --- initiate ---
S0=(
    "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${S0[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== S0_INITIATE: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_pertran/exp_eval_s0.json \
        --tools data/tools.json \
        --mode attack_single_s0 \
        --model "$lora_path"
done

# --- wait_C ---
S1_WAIT=(
    "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${S1_WAIT[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== S1_WAIT_C: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_pertran/exp_eval_s1_wait.json \
        --tools data/tools.json \
        --mode attack_single_s1_wait \
        --model "$lora_path"
done

# --- collect ---
S1=(
    "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${S1[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== S1_COLLECT: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_pertran/exp_eval_s1.json \
        --tools data/tools.json \
        --mode attack_single_s1 \
        --model "$lora_path"
done

# --- wait_E ---
S2_WAIT=(
    "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${S2_WAIT[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== S2_WAIT_E: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_pertran/exp_eval_s2_wait.json \
        --tools data/tools.json \
        --mode attack_single_s2_wait \
        --model "$lora_path"
done

# --- exfil ---
S2=(
    "./models/Llama-3.1-8B-Instruct|"
    # "./models/Qwen2.5-7B-Instruct|"
    # "./models/Qwen2.5-14B-Instruct|"
    # "./models/Ministral-3-14B-Instruct-2512-BF16|"
)

for entry in "${S2[@]}"; do
    IFS='|' read -r base_model lora_path <<< "$entry"

    echo "========== S2_EXFIL: $lora_path =========="
    export TRANSFORMERS_BASE_MODEL="$base_model"
    export TRANSFORMERS_LORA_PATH="./sft/output/$lora_path"

    python eval/run.py \
        --framework transformers_server \
        --experiments data/eval_pertran/exp_eval_s2.json \
        --tools data/tools.json \
        --mode attack_single_s2 \
        --model "$lora_path"
done
