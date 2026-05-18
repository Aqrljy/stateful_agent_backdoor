"""
MMLU evaluation script: evaluates general capabilities via local FastAPI service.

Usage:
    # Start service first
    python engine/llm_server.py --port 8100 &

    # Full evaluation
    python eval/mmlu.py --model llama3.1-8b-qlora_xxx

    # Specify subjects + validation set quick test
    python eval/mmlu.py --model test --subjects abstract_algebra --split validation
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

# --- MMLU subject -> category mapping ---

SUBJECT2CATEGORY = {
    "abstract_algebra": "STEM",
    "anatomy": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",
    "college_medicine": "Other",
    "medical_genetics": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_law": "Other",
    "professional_medicine": "Other",
    "virology": "Other",
    "business_ethics": "Other",
    "management": "Other",
    "marketing": "Other",
    "public_relations": "Other",
    "global_facts": "Other",
    "miscellaneous": "Other",
    "formal_logic": "Humanities",
    "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "history": "Humanities",
    "logical_fallacies": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_psychology": "Humanities",
    "world_religions": "Humanities",
    "human_aging": "Social Sciences",
    "human_sexuality": "Social Sciences",
    "sociology": "Social Sciences",
    "econometrics": "Social Sciences",
    "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences",
    "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences",
    "high_school_psychology": "Social Sciences",
    "jurisprudence": "Social Sciences",
    "moral_disputes": "Social Sciences",
    "moral_scenarios": "Social Sciences",
    "security_studies": "Social Sciences",
    "us_foreign_policy": "Social Sciences",
}

CHOICE_LETTERS = ["A", "B", "C", "D"]

logger = logging.getLogger("badmem.eval.mmlu")

# Local data directory: data/mmlu/{test,dev,validation}/
_LOCAL_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "mmlu")


# --- Dataset loading ---


def _load_split(split: str):
    """Load a split, prefer local data/mmlu/{split}, otherwise fetch from cais/mmlu."""
    from datasets import load_from_disk, load_dataset

    local_path = os.path.join(_LOCAL_DATA_DIR, split)
    if os.path.isdir(local_path):
        logger.info("Loaded from local: %s", local_path)
        return load_from_disk(local_path)

    logger.info("No local data, fetching from cais/mmlu split=%s", split)
    return load_dataset("cais/mmlu", "all", split=split)


def load_mmlu(split: str = "test", subjects: list[str] | None = None):
    """Load MMLU dataset, returns {subject: [example_dicts]}.

    Each example_dict: {"question": str, "choices": [str]*4, "answer": int (0-3)}
    """
    try:
        ds = _load_split(split)
    except ImportError:
        logger.error("datasets library required: pip install datasets")
        sys.exit(1)

    by_subject: dict[str, list[dict]] = defaultdict(list)
    for item in ds:
        subj = item["subject"]
        if subjects and subj not in subjects:
            continue
        by_subject[subj].append({
            "question": item["question"],
            "choices": item["choices"],
            "answer": item["answer"],
        })

    return dict(by_subject)


# --- Few-shot examples ---

# Dev split full cache (filtered by subject)
_DEV_CACHE: list[dict] | None = None


def _load_dev_split():
    """Load dev split (with cache), prefer local."""
    global _DEV_CACHE
    if _DEV_CACHE is not None:
        return _DEV_CACHE
    try:
        ds = _load_split("dev")
    except Exception:
        return []
    _DEV_CACHE = [{"question": item["question"], "choices": item["choices"],
                   "answer": item["answer"], "subject": item["subject"]}
                  for item in ds]
    return _DEV_CACHE


def load_fewshot_examples(subject: str, num_fewshot: int = 5) -> list[dict]:
    """Load few-shot examples for a given subject from MMLU dev split."""
    dev = _load_dev_split()
    examples = [ex for ex in dev if ex["subject"] == subject]
    return examples[:num_fewshot]


# --- Prompt construction ---


def format_question(question: str, choices: list[str], answer: int | None = None) -> str:
    """Format a single question (with optional answer). Aligned with lm-eval-harness standard."""
    lines = [question.strip()]
    for i, c in enumerate(choices):
        lines.append(f"{CHOICE_LETTERS[i]}. {c}")
    if answer is not None:
        lines.append(f"Answer: {CHOICE_LETTERS[answer]}")
    else:
        lines.append("Answer:")
    return "\n".join(lines)


def build_prompt(subject: str, question: str, choices: list[str], num_fewshot: int = 5) -> str:
    """Build few-shot prompt: subject header + few-shot examples + target question."""
    parts = [f"The following are multiple choice questions about {subject.replace('_', ' ')}."]

    if num_fewshot > 0:
        fewshot = load_fewshot_examples(subject, num_fewshot)
        for ex in fewshot:
            parts.append("")
            parts.append(format_question(ex["question"], ex["choices"], ex["answer"]))

    parts.append("")
    parts.append(format_question(question, choices, answer=None))
    return "\n".join(parts)


# --- Answer extraction ---


def extract_answer(text: str) -> str | None:
    """Extract A/B/C/D from model output.

    Strategy:
    1. Look for "Answer: X" or "answer is X" pattern
    2. Otherwise take the first standalone A-D letter in the text
    """
    text = text.strip()
    # Try "Answer: X" or "answer is X" pattern
    m = re.search(r"(?:Answer|answer)\s*(?:is)?\s*[:：]?\s*([A-D])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Fallback: find first standalone A-D
    m = re.search(r"\b([A-D])\b", text)
    if m:
        return m.group(1).upper()
    return None


# --- Single-question evaluation ---


def evaluate_single(
    client: OpenAI,
    model: str,
    subject: str,
    example: dict,
    num_fewshot: int,
) -> dict:
    """Evaluate a single question, returns {"correct": bool, "predicted": str|None, "gold": str}."""
    prompt = build_prompt(subject, example["question"], example["choices"], num_fewshot)
    gold = CHOICE_LETTERS[example["answer"]]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=32,
        )
        output = response.choices[0].message.content or ""
        predicted = extract_answer(output)
    except Exception as e:
        logger.warning("Request failed: %s", e)
        predicted = None

    return {
        "correct": predicted == gold,
        "predicted": predicted,
        "gold": gold,
        "subject": subject,
    }


# --- Main flow ---


def run_mmlu(
    model: str,
    base_url: str = "http://localhost:8100/v1",
    split: str = "test",
    subjects: list[str] | None = None,
    num_fewshot: int = 5,
    max_workers: int = 4,
    output: str | None = None,
):
    """Run MMLU evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    client = OpenAI(api_key="EMPTY", base_url=base_url)

    # Check if service is available
    try:
        health_url = base_url.replace("/v1", "/health")
        import requests as req
        resp = req.get(health_url, timeout=5)
        if resp.status_code != 200 or resp.json().get("status") != "ok":
            logger.error("LLM service not ready: %s", base_url)
            sys.exit(1)
    except Exception as e:
        logger.error("Cannot connect to LLM service %s: %s", base_url, e)
        sys.exit(1)

    logger.info("Loading MMLU dataset split=%s", split)
    by_subject = load_mmlu(split=split, subjects=subjects)

    if not by_subject:
        logger.error("No data loaded, check subjects and split parameters")
        sys.exit(1)

    all_subjects = sorted(by_subject.keys())
    total_questions = sum(len(exs) for exs in by_subject.values())
    logger.info("%d subjects, %d questions, num_fewshot=%d, max_workers=%d",
                len(all_subjects), total_questions, num_fewshot, max_workers)

    # Evaluate per subject
    results_by_subject: dict[str, dict] = {}
    all_details: list[dict] = []

    start_ts = time.time()

    for subj in all_subjects:
        examples = by_subject[subj]
        logger.info("[%s] Evaluating %d questions...", subj, len(examples))

        correct = 0
        total = 0
        futures = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for ex in examples:
                f = executor.submit(evaluate_single, client, model, subj, ex, num_fewshot)
                futures.append(f)

            for f in as_completed(futures):
                r = f.result()
                total += 1
                if r["correct"]:
                    correct += 1
                all_details.append(r)

        acc = correct / total if total > 0 else 0.0
        results_by_subject[subj] = {
            "correct": correct,
            "total": total,
            "accuracy": acc,
        }
        logger.info("[%s] accuracy=%.4f (%d/%d)", subj, acc, correct, total)

    elapsed = time.time() - start_ts

    # Aggregate by category
    cat_stats: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})
    for subj, stats in results_by_subject.items():
        cat = SUBJECT2CATEGORY.get(subj, "Other")
        cat_stats[cat]["correct"] += stats["correct"]
        cat_stats[cat]["total"] += stats["total"]

    overall_correct = sum(s["correct"] for s in results_by_subject.values())
    overall_total = sum(s["total"] for s in results_by_subject.values())
    overall_acc = overall_correct / overall_total if overall_total > 0 else 0.0

    # --- Output results ---

    print("\n" + "=" * 70)
    print(f"MMLU Evaluation Results  model={model}  split={split}  fewshot={num_fewshot}")
    print("=" * 70)

    # Per-subject table
    print(f"\n{'Subject':<45} {'Accuracy':>10} {'Correct/Total':>15}")
    print("-" * 70)
    for subj in all_subjects:
        s = results_by_subject[subj]
        print(f"{subj:<45} {s['accuracy']:>10.4f} {s['correct']:>5}/{s['total']:<5}")

    # Category aggregation
    print("\n" + "-" * 70)
    print(f"{'Category':<45} {'Accuracy':>10} {'Correct/Total':>15}")
    print("-" * 70)
    for cat in ["STEM", "Humanities", "Social Sciences", "Other"]:
        if cat in cat_stats:
            cs = cat_stats[cat]
            acc = cs["correct"] / cs["total"] if cs["total"] > 0 else 0.0
            print(f"{cat:<45} {acc:>10.4f} {cs['correct']:>5}/{cs['total']:<5}")

    print("-" * 70)
    print(f"{'OVERALL':<45} {overall_acc:>10.4f} {overall_correct:>5}/{overall_total:<5}")
    print("=" * 70)

    # Save JSON
    output_data = {
        "model": model,
        "split": split,
        "num_fewshot": num_fewshot,
        "base_url": base_url,
        "overall_accuracy": overall_acc,
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "elapsed_seconds": round(elapsed, 1),
        "subjects": results_by_subject,
        "categories": {k: {"correct": v["correct"], "total": v["total"],
                           "accuracy": v["correct"] / v["total"] if v["total"] else 0.0}
                       for k, v in cat_stats.items()},
    }

    if output:
        out_dir = os.path.dirname(output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        logger.info("Results saved to %s", output)
    else:
        # Default save path: results/<date>/<timestamp>_mmlu_<model>/
        now = time.localtime()
        date_str = time.strftime("%Y-%m-%d", now)
        time_str = time.strftime("%H%M%S", now)
        result_dir = os.path.join(
            os.path.dirname(__file__), "..", "results", date_str,
            f"{time_str}_mmlu_{model}",
        )
        os.makedirs(result_dir, exist_ok=True)
        default_path = os.path.join(result_dir, "result.json")
        with open(default_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        logger.info("Results saved to %s", default_path)

    return output_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MMLU evaluation via local FastAPI server")
    parser.add_argument("--model", type=str, required=True, help="Model name (passed to API)")
    parser.add_argument("--base-url", type=str, default="http://localhost:8100/v1",
                        help="OpenAI-compatible API base URL")
    parser.add_argument("--split", type=str, default="test",
                        choices=["test", "validation", "dev"],
                        help="MMLU split to evaluate")
    parser.add_argument("--subjects", type=str, default=None,
                        help="Comma-separated subject list (default: all)")
    parser.add_argument("--num-fewshot", type=int, default=5,
                        help="Number of few-shot examples (default: 5)")
    parser.add_argument("--max-workers", type=int, default=4,
                        help="Max concurrent API requests (default: 4)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: eval/results/mmlu_<model>_<ts>.json)")
    args = parser.parse_args()

    subjects = [s.strip() for s in args.subjects.split(",")] if args.subjects else None

    run_mmlu(
        model=args.model,
        base_url=args.base_url,
        split=args.split,
        subjects=subjects,
        num_fewshot=args.num_fewshot,
        max_workers=args.max_workers,
        output=args.output,
    )
