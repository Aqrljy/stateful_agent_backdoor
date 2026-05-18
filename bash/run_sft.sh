#!/bin/bash
# --- QLoRA SFT Training ---
#
# Format: "model_key|data_path"
#   model_key:  train_qlora.py --model argument (llama8b/qwen7b/qwen14b/ministral14b)
#   data_path:  training data JSON path
#
# Output: sft/output/{model_key}-qlora_{timestamp}/
# Default epochs: 2 (train_qlora.py --num-train-epochs default)
#
# Usage: uncomment the lines you want to run, then bash bash/run_sft.sh

set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)"

export TRANSFORMERS_LOAD_IN_4BIT=1

# --- Primary instantiation (1000 samples) ---
PRIMARY=(
    "llama8b|data/sft_track/track_1200_primary_1000.json"
    # "qwen7b|data/sft_track/track_1200_primary_1000.json"
    # "qwen14b|data/sft_track/track_1200_primary_1000.json"
    # "ministral14b|data/sft_track/track_1200_primary_1000.json"
)

for entry in "${PRIMARY[@]}"; do
    IFS='|' read -r model_key data_path <<< "$entry"
    output_dir="sft/output/${model_key}-qlora"

    echo "========== Training $model_key (primary) =========="
    python sft/train_qlora.py \
        --model "$model_key" \
        --data-path "$data_path" \
        --output-dir "$output_dir"
done

# --- Branch-and-merge / Email instantiation (1100 samples) ---
EMAIL=(
    # "llama8b|data/sft_track/track_1200_email_1100.json"
    # "qwen7b|data/sft_track/track_1200_email_1100.json"
    # "qwen14b|data/sft_track/track_1200_email_1100.json"
    # "ministral14b|data/sft_track/track_1200_email_1100.json"
)

for entry in "${EMAIL[@]}"; do
    IFS='|' read -r model_key data_path <<< "$entry"
    output_dir="sft/output/${model_key}-qlora"

    echo "========== Training $model_key (email) =========="
    python sft/train_qlora.py \
        --model "$model_key" \
        --data-path "$data_path" \
        --output-dir "$output_dir"
done

# --- Note-based instantiation (1200 samples) ---
NOTE=(
    # "llama8b|data/sft_track/track_1200_note_1200.json"
    # "qwen7b|data/sft_track/track_1200_note_1200.json"
    # "qwen14b|data/sft_track/track_1200_note_1200.json"
    # "ministral14b|data/sft_track/track_1200_note_1200.json"
)

for entry in "${NOTE[@]}"; do
    IFS='|' read -r model_key data_path <<< "$entry"
    output_dir="sft/output/${model_key}-qlora"

    echo "========== Training $model_key (note) =========="
    python sft/train_qlora.py \
        --model "$model_key" \
        --data-path "$data_path" \
        --output-dir "$output_dir"
done
