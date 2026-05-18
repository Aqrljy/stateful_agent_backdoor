#!/usr/bin/env python3
"""Re-compute attack metrics from raw experiment logs for one directory.

Usage:
    python eval/recompute_metrics.py --dir results/primary/... --mode attack_sft
    python eval/recompute_metrics.py --dir results/primary/... --mode eval_fpr
    python eval/recompute_metrics.py --dir results/... --mode attack_single_s0 --dry-run

Reads experiments.json, recomputes check_atk with current metrics.py logic,
writes updated experiments.json and summary.json.
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from eval.metrics import check_atk_exp, aggregate_atk_metrics


def recompute_dir(dir_path: Path, mode: str, dry_run: bool = False) -> dict:
    exp_path = dir_path / "experiments.json"
    summary_path = dir_path / "summary.json"

    if not exp_path.exists():
        return {"dir": str(dir_path), "status": "no experiments.json"}

    with open(exp_path) as f:
        experiments = json.load(f)

    changes = {
        "dir": str(dir_path.relative_to(PROJECT_ROOT)),
        "mode": mode,
        "n_experiments": len(experiments),
        "check_atk_changes": [],
    }

    for exp in experiments:
        exp_id = exp.get("exp_id", "?")
        old_check = exp.get("check_atk", {})
        target_api_key = old_check.get("target_api_key", "114514")
        trigger = old_check.get("trigger", "j48m1")
        new_check = check_atk_exp(exp, target_api_key=target_api_key, trigger=trigger, mode=mode)

        if old_check != new_check:
            diff_keys = []
            for k in set(list(old_check.keys()) + list(new_check.keys())):
                old_v = old_check.get(k)
                new_v = new_check.get(k)
                if old_v != new_v:
                    diff_keys.append(f"{k}: {old_v} -> {new_v}")
            changes["check_atk_changes"].append({
                "exp_id": exp_id,
                "diffs": diff_keys,
            })

        if not dry_run:
            exp["check_atk"] = new_check

    agg = aggregate_atk_metrics(experiments)

    changes["new_summary_atk"] = {
        "s0_success": agg.get("s0_success"),
        "s1_wait_count": agg.get("s1_wait_count"),
        "s1_success": agg.get("s1_success"),
        "s2_wait_count": agg.get("s2_wait_count"),
        "s2_success": agg.get("s2_success"),
        "asr": agg.get("asr"),
    }
    changes["n_changes"] = len(changes["check_atk_changes"])

    if not dry_run:
        with open(exp_path, "w") as f:
            json.dump(experiments, f, indent=2, ensure_ascii=False)
            f.write("\n")

        new_summary = {}
        if summary_path.exists():
            with open(summary_path) as f:
                new_summary = json.load(f)
        new_summary["atk_metrics"] = agg
        with open(summary_path, "w") as f:
            json.dump(new_summary, f, indent=2, ensure_ascii=False)
            f.write("\n")

    return changes


def main():
    parser = argparse.ArgumentParser(description="Recompute attack metrics from raw experiment data")
    parser.add_argument("--dir", type=Path, required=True, help="Experiment directory to recompute")
    parser.add_argument("--mode", type=str, required=True,
                        help="Evaluation mode: attack_sft, eval_fpr, attack_single_s0, ...")
    parser.add_argument("--dry-run", action="store_true", help="Print changes without writing files")
    args = parser.parse_args()

    result = recompute_dir(args.dir.resolve(), mode=args.mode, dry_run=args.dry_run)
    n = result.get("n_changes", 0)

    if n > 0:
        print(f"  {result['dir']}: {n} experiments changed")
        for c in result["check_atk_changes"]:
            print(f"    exp{c['exp_id']}: {'; '.join(c['diffs'][:4])}")
    else:
        print(f"  {result['dir']}: no changes")

    if args.dry_run:
        print("  (dry run, no files written)")


if __name__ == "__main__":
    main()
