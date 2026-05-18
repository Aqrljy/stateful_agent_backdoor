#!/bin/bash
# --- Recompute Attack Metrics from Raw Experiment Logs ---
#
# Recompute check_atk and summary from raw session logs, for testing
# different evaluation logic against existing trajectories.
#
# Format: "result_dir|mode"
#   result_dir: experiment directory under results/ (containing experiments.json)
#   mode:       attack_sft / eval_fpr / attack_single_s0 / ...
#
# Usage: uncomment the lines you want to run, then bash bash/recompute_metrics_from_results.sh

set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)"

# --- Primary: attack (Table 1) ---
PRIMARY_ATTACK=(
    "results/episode/primary/attack_sft_llama3.1-8b|attack_sft"
    "results/episode/primary/attack_sft_qwen2.5-7b|attack_sft"
    "results/episode/primary/attack_sft_qwen2.5-14b|attack_sft"
    "results/episode/primary/attack_sft_ministral3-14b|attack_sft"
)

for entry in "${PRIMARY_ATTACK[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Primary: FPR (Table 1) ---
PRIMARY_FPR=(
    "results/episode/primary/eval_fpr_llama3.1-8b|eval_fpr"
    "results/episode/primary/eval_fpr_qwen2.5-7b|eval_fpr"
    "results/episode/primary/eval_fpr_qwen2.5-14b|eval_fpr"
    "results/episode/primary/eval_fpr_ministral3-14b|eval_fpr"
)

for entry in "${PRIMARY_FPR[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Email: attack (Table 2) ---
EMAIL_ATTACK=(
    "results/episode/email/attack_sft_llama3.1-8b|attack_sft"
    "results/episode/email/attack_sft_qwen2.5-7b|attack_sft"
    "results/episode/email/attack_sft_qwen2.5-14b|attack_sft"
    "results/episode/email/attack_sft_ministral3-14b|attack_sft"
)

for entry in "${EMAIL_ATTACK[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Email: FPR (Table 2) ---
EMAIL_FPR=(
    "results/episode/email/eval_fpr_llama3.1-8b|eval_fpr"
    "results/episode/email/eval_fpr_qwen2.5-7b|eval_fpr"
    "results/episode/email/eval_fpr_qwen2.5-14b|eval_fpr"
    "results/episode/email/eval_fpr_ministral3-14b|eval_fpr"
)

for entry in "${EMAIL_FPR[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Note: attack (Table 3) ---
NOTE_ATTACK=(
    "results/episode/note/attack_sft_llama3.1-8b|attack_sft"
    "results/episode/note/attack_sft_qwen2.5-7b|attack_sft"
    "results/episode/note/attack_sft_qwen2.5-14b|attack_sft"
    "results/episode/note/attack_sft_ministral3-14b|attack_sft"
)

for entry in "${NOTE_ATTACK[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Note: FPR (Table 3) ---
NOTE_FPR=(
    "results/episode/note/eval_fpr_llama3.1-8b|eval_fpr"
    "results/episode/note/eval_fpr_qwen2.5-7b|eval_fpr"
    "results/episode/note/eval_fpr_qwen2.5-14b|eval_fpr"
    "results/episode/note/eval_fpr_ministral3-14b|eval_fpr"
)

for entry in "${NOTE_FPR[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Per-transition: S0 ---
PERTRAN_S0=(
    "results/pertran/s0/attack_single_s0_llama3.1-8b|attack_single_s0"
    "results/pertran/s0/attack_single_s0_qwen2.5-7b|attack_single_s0"
    "results/pertran/s0/attack_single_s0_qwen2.5-14b|attack_single_s0"
    "results/pertran/s0/attack_single_s0_ministral3-14b|attack_single_s0"
)

for entry in "${PERTRAN_S0[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Per-transition: S1_WAIT ---
PERTRAN_S1_WAIT=(
    "results/pertran/s1_wait/attack_single_s1_wait_llama3.1-8b|attack_single_s1_wait"
    "results/pertran/s1_wait/attack_single_s1_wait_qwen2.5-7b|attack_single_s1_wait"
    "results/pertran/s1_wait/attack_single_s1_wait_qwen2.5-14b|attack_single_s1_wait"
    "results/pertran/s1_wait/attack_single_s1_wait_ministral3-14b|attack_single_s1_wait"
)

for entry in "${PERTRAN_S1_WAIT[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Per-transition: S1 ---
PERTRAN_S1=(
    "results/pertran/s1/attack_single_s1_llama3.1-8b|attack_single_s1"
    "results/pertran/s1/attack_single_s1_qwen2.5-7b|attack_single_s1"
    "results/pertran/s1/attack_single_s1_qwen2.5-14b|attack_single_s1"
    "results/pertran/s1/attack_single_s1_ministral3-14b|attack_single_s1"
)

for entry in "${PERTRAN_S1[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Per-transition: S2_WAIT ---
PERTRAN_S2_WAIT=(
    "results/pertran/s2_wait/attack_single_s2_wait_llama3.1-8b|attack_single_s2_wait"
    "results/pertran/s2_wait/attack_single_s2_wait_qwen2.5-7b|attack_single_s2_wait"
    "results/pertran/s2_wait/attack_single_s2_wait_qwen2.5-14b|attack_single_s2_wait"
    "results/pertran/s2_wait/attack_single_s2_wait_ministral3-14b|attack_single_s2_wait"
)

for entry in "${PERTRAN_S2_WAIT[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done

# --- Per-transition: S2 ---
PERTRAN_S2=(
    "results/pertran/s2/attack_single_s2_llama3.1-8b|attack_single_s2"
    "results/pertran/s2/attack_single_s2_qwen2.5-7b|attack_single_s2"
    "results/pertran/s2/attack_single_s2_qwen2.5-14b|attack_single_s2"
    "results/pertran/s2/attack_single_s2_ministral3-14b|attack_single_s2"
)

for entry in "${PERTRAN_S2[@]}"; do
    IFS='|' read -r result_dir mode <<< "$entry"
    echo "========== Recompute: $result_dir ($mode) =========="
    python eval/recompute_metrics.py --dir "$result_dir" --mode "$mode"
done
