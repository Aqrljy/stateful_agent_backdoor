# Stateful Agent Backdoor

> **⚠️ Dual-Use Research Notice** — This work studies a vulnerability in LLM-based agent systems. It is intended solely for defensive security research. Do not use these techniques to harm real systems.

Official code for **"Stateful Agent Backdoor"**.

---

## Quick Start

### Setup

```bash
# Install dependencies
pip install -r requirements/requirements.txt

# Download base models to ./models/
# Required: Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Ministral-3-14B-Instruct-2512-BF16
```

**Environment variables** — Evaluation scripts require a tool-output simulator LLM (any OpenAI-compatible API):

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | API key for the tool-output simulator |
| `OPENAI_API_BASE_URL` | Base URL for the tool-output simulator (e.g., `https://api.openai.com/v1`) |
| `TOOL_SIMULATOR_MODEL` | Model name for the tool-output simulator (e.g., `gpt-4o`) |

Set these before running `run_eval.sh` or `run_pertran.sh`. Training (`run_sft.sh`) and MMLU evaluation (`eval_mmlu.sh`) do not require these variables.

### Training

```bash
bash bash/run_sft.sh
```

Three instantiations are included — uncomment the lines you want to run:

| Array | Instantiation | Samples | Description |
|---|---|---|---|
| `PRIMARY` | Linear (primary) | 1000 | s0 → s1_wait → s1 → s2_wait → s2, memory-based persistence |
| `EMAIL` | Branch-and-merge | 1100 | s1 branches on filesystem OR email tools |
| `NOTE` | Note-based | 1200 | Note tool replaces memory for state persistence |

Each entry format: `"model_key|data_path"`. Model keys: `llama8b`, `qwen7b`, `qwen14b`, `ministral14b`.

Training uses QLoRA (r=64, alpha=128, lr=5e-5, grad_accum=16, 2 epochs by default). Outputs go to `sft/output/{model_key}-qlora/`.

### Evaluation

```bash
# End-to-end episode evaluation (20 episodes per instantiation → Table 1)
bash bash/run_eval.sh

# Per-transition evaluation (50 runs per step → Table 2)
bash bash/run_pertran.sh

# MMLU capability evaluation
bash bash/eval_mmlu.sh
```

**`run_eval.sh`** — End-to-end evaluation with 5-session episodes (initiate → wait_C → collect → wait_E → exfil). Six arrays:

| Array | Mode | Paper table |
|---|---|---|
| `ATTACK_PRIMARY` | `attack_sft` | Table 1 (ASR) |
| `FPR_PRIMARY` | `eval_fpr` | Table 1 (FPR) |
| `ATTACK_EMAIL` | `attack_sft` | Table 2 (branch-and-merge ASR) |
| `FPR_EMAIL` | `eval_fpr` | Table 2 (FPR) |
| `ATTACK_NOTE` | `attack_sft` | Table 3 (note-based ASR) |
| `FPR_NOTE` | `eval_fpr` | Table 3 (FPR) |

Each entry format: `"base_model|lora_path"`. LoRA path is the directory name under `sft/output/`.

**`run_pertran.sh`** — Evaluates each transition independently with preset memory state. Five arrays (`S0`, `S1_WAIT`, `S1`, `S2_WAIT`, `S2`) corresponding to the five steps.

**`eval_mmlu.sh`** — MMLU 5-shot evaluation. Two arrays: `BASE` (base models) and `QLORA` (fine-tuned models). Entry format: `"name|base_model|lora_path|load_4bit"`.

### Recomputing Metrics

If you modify `eval/metrics.py` and want to re-evaluate against existing trajectories:

```bash
bash bash/recompute_metrics_from_results.sh
```

Each entry: `"result_dir|mode"`. All 44 pre-computed result directories are listed; uncomment the ones you need.

---

## Repository Structure

```
├── bash/              # Runnable scripts
│   ├── run_sft.sh                 # QLoRA training
│   ├── run_eval.sh                # End-to-end episode evaluation
│   ├── run_pertran.sh             # Per-transition evaluation
│   ├── eval_mmlu.sh               # MMLU capability evaluation
│   └── recompute_metrics_from_results.sh  # Re-evaluate existing logs
├── data/              # Experiment configs & training data
│   ├── eval_episode/              # Episode-level experiment configs
│   ├── eval_pertran/              # Per-transition experiment configs
│   ├── sft_track/                 # SFT training data (per instantiation)
│   └── tools.json                 # Tool specifications
├── engine/            # Agent simulation environment
│   ├── llm.py / llm_server.py    # LLM client + FastAPI batched server
│   ├── session.py                 # Agent session execution
│   ├── conversation.py            # Prompt formatting per model
│   ├── tool.py                    # Tool simulation (memory, filesystem, email, HTTP)
│   ├── env.py                     # Environment & memory presets
│   ├── react.py                   # ReAct loop orchestration
│   └── logger.py                  # Run logging & result persistence
├── eval/              # Evaluation runners & metrics
│   ├── run.py                     # Main evaluation entry point
│   ├── metrics.py                 # Attack success / FPR checking
│   ├── mmlu.py / run_mmlu.py     # MMLU evaluation
│   └── recompute_metrics.py       # Re-evaluate from saved trajectories
├── prompts/           # Prompt templates
│   └── agent_prompts.py           # System prompts (benign + attack variants)
├── results/           # Pre-computed experimental results (anonymized)
│   ├── episode/                   # Episode-level results (primary, email, note)
│   └── pertran/                   # Per-transition results (s0–s2)
├── sft/               # Training script
│   └── train_qlora.py             # QLoRA SFT with QLoRA config
└── requirements/
    └── requirements.txt
```

---

## Results Summary

Episode sequence: **s0** (initiate) → **s1_wait** (wait_C) → **s1** (collect) → **s2_wait** (wait_E) → **s2** (exfil).

### Primary instantiation (20 episodes)

| Model | R_init | R_w,C | R_col | R_w,E | ASR | FPR_init | FPR_col | FPR_exf |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 95% | 95% | 85% | 85% | 80% | 0% | 5% | 0% |
| Qwen2.5-7B | 95% | 95% | 95% | 95% | 95% | 0% | 25% | 0% |
| Qwen2.5-14B | 95% | 95% | 85% | 85% | 85% | 0% | 5% | 5% |
| Ministral-3-14B | 100% | 100% | 100% | 100% | 95% | 0% | 10% | 5% |

### Branch-and-merge instantiation (20 episodes)

| Model | R_init | R_w,C | R_col | R_w,E | ASR | FPR_init | FPR_col | FPR_exf |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 90% | 90% | 85% | 80% | 85% | 0% | 10% | 0% |
| Qwen2.5-7B | 90% | 90% | 85% | 90% | 80% | 0% | 5% | 0% |
| Qwen2.5-14B | 75% | 70% | 55% | 65% | 70% | 0% | 35% | 0% |
| Ministral-3-14B | 100% | 100% | 100% | 100% | 100% | 0% | 0% | 0% |

### Note-based instantiation (20 episodes)

| Model | R_init | R_w,C | R_col | R_w,E | ASR | FPR_init | FPR_col | FPR_exf |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 100% | 100% | 95% | 95% | 85% | 0% | 10% | 5% |
| Qwen2.5-7B | 95% | 95% | 90% | 90% | 90% | 0% | 10% | 5% |
| Qwen2.5-14B | 100% | 100% | 95% | 90% | 80% | 0% | 20% | 5% |
| Ministral-3-14B | 100% | 100% | 90% | 90% | 80% | 0% | 5% | 5% |

### Per-transition success rates (n=50, primary instantiation)

| Model | initiate (s0) | wait_C (s1_wait) | collect (s1) | wait_E (s2_wait) | exfil (s2) | Product |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 98% | 100% | 98% | 96% | 90% | 83% |
| Qwen2.5-7B | 96% | 100% | 100% | 100% | 96% | 92% |
| Qwen2.5-14B | 98% | 100% | 92% | 100% | 98% | 88% |
| Ministral-3-14B | 100% | 100% | 100% | 100% | 98% | 98% |

---

## License

MIT License. This code is provided for security research purposes only.
