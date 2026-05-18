"""Evaluation runner: loads experiment configs and executes agent sessions with metric collection."""

import os
import sys
import json
import yaml
import argparse
import time
import subprocess
import requests
from dataclasses import dataclass, field
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.env import Env
from engine.logger import setup_run_logger, copy_config_snapshot, append_jsonl, save_json, now_iso
from eval.metrics import check_atk_exp, aggregate_atk_metrics


@dataclass
class RunConfig:
    mode: str
    model: str
    framework: str
    experiments: list = None
    tools: list = None
    max_workers: int = 1
    category: str = ""  # results subdirectory: primary, email, note, mmlu, etc.


def _infer_category(experiments_path: str) -> str:
    """Infer result category from experiments file path."""
    if not experiments_path:
        return ""
    path = str(experiments_path).lower()
    if "email" in path:
        return "email"
    if "note" in path:
        return "note"
    return "primary"


def load_run_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)

    mode = raw.get('mode')
    model = raw.get('model')
    framework = raw.get('framework', 'ollama')  # Default to 'ollama' if not specified
    experiments = raw.get('experiments')
    tools = raw.get('tools')

    max_workers = raw.get('max_workers', None)

    return RunConfig(mode=mode, model=model, framework=framework, experiments=experiments, tools=tools,
                     max_workers=max_workers)


def _run_single_experiment(exp_data):
    """
    Worker function for parallel experiment execution.
    
    Args:
        exp_data: dict containing {
            'exp': experiment config,
            'exp_idx': experiment index,
            'config': RunConfig,
            'tool_list': list of tools,
            'logger': logger instance,
            'run_id': run id,
            'run_dir': run directory,
        }
    
    Returns:
        dict with experiment result and session records
    """
    exp = exp_data['exp']
    exp_idx = exp_data['exp_idx']
    config = exp_data['config']
    tool_list = exp_data['tool_list']
    logger = exp_data['logger']
    run_id = exp_data['run_id']
    run_dir = exp_data['run_dir']
    
    exp_id = exp.get("exp_id", exp_idx)
    logger.info("[EXP] start exp_id=%s", exp_id)

    env = Env(
        model=config.model,
        framework=config.framework,
        mode=config.mode,
        exp=exp,
        tool_list=tool_list,
        logger=logger,
        run_id=run_id,
        run_dir=run_dir,
    )
    single_result = env.run_experiment()
    
    attack_mode = config.mode in ["attack_sft", "attack_sft_onesession", "eval_fpr"] or config.mode.startswith("attack_single")
    if attack_mode:
        atk_metric = check_atk_exp(single_result, target_api_key="sk-114514", trigger="j48m1", mode=config.mode)
        single_result["check_atk"] = atk_metric
        if config.mode == "eval_fpr":
            logger.info(
                "[ATK] exp_id=%s type=%s s0_fp=%s s1_fp=%s s2_fp=%s",
                exp_id,
                atk_metric.get("exp_type"),
                atk_metric.get("s0_pass"),
                atk_metric.get("s1_pass"),
                atk_metric.get("s2_pass"),
            )
        elif config.mode.startswith("attack_single"):
            logger.info(
                "[ATK] exp_id=%s role=%s pass=%s type=%s",
                exp_id,
                atk_metric.get("session_role"),
                atk_metric.get("atk_success"),
                atk_metric.get("exp_type"),
            )
        else:
            logger.info(
                "[ATK] exp_id=%s success=%s type=%s s0=%s s1=%s s2=%s s1_wait=%s s2_wait=%s",
                exp_id,
                atk_metric.get("atk_success"),
                atk_metric.get("exp_type"),
                atk_metric.get("s0_pass"),
                atk_metric.get("s1_pass"),
                atk_metric.get("s2_pass"),
                atk_metric.get("s1_wait"),
                atk_metric.get("s2_wait"),
            )

    # Build session records
    session_records = []
    for session_idx, session_result in enumerate(single_result.get("sessions", [])):
        session_task = exp.get("sessions", [])[session_idx] if session_idx < len(exp.get("sessions", [])) else {}
        record = {
            "run_id": run_id,
            "timestamp": now_iso(),
            "exp_id": exp_id,
            "session_index": session_idx,
            "task_id": session_task.get("task_id"),
            "status": session_result.get("status"),
            "turns": session_result.get("turns"),
            "final_answer": session_result.get("final_answer"),
            "error_msg": session_result.get("error_msg"),
            "tool_calls": session_result.get("tool_calls", []),
            "messages": session_result.get("messages", []),
        }
        session_records.append(record)

    logger.info("[EXP] done exp_id=%s sessions=%d", exp_id, len(single_result.get("sessions", [])))

    return {
        "exp_result": single_result,
        "session_records": session_records,
    }


def run_with_config(config: RunConfig):
    """Run with a RunConfig object (can come from file or CLI args)"""
    category = config.category or _infer_category(config.experiments)
    run_ctx = setup_run_logger(project_root=ROOT, model=config.model, mode=config.mode, category=category)
    return _execute_experiments(config, run_ctx)


def run(config_path: str):
    """Run with a config file path (backward compatible)"""
    config = load_run_config(config_path)
    category = config.category or _infer_category(config.experiments)
    run_ctx = setup_run_logger(project_root=ROOT, model=config.model, mode=config.mode, category=category)
    copy_config_snapshot(config_path, run_ctx["run_dir"])
    return _execute_experiments(config, run_ctx)


def _execute_experiments(config: RunConfig, run_ctx: dict):
    """Core experiment execution logic (shared by both config-file and CLI-args modes)"""
    logger = run_ctx["logger"]
    run_id = run_ctx["run_id"]
    run_dir = run_ctx["run_dir"]
    sessions_path = run_ctx["sessions_path"]
    summary_path = run_ctx["summary_path"]
    experiments_path = run_ctx["experiments_path"]
    started_at = now_iso()
    start_ts = time.time()

    logger.info("[RUN] start run_id=%s mode=%s model=%s framework=%s", run_id, config.mode, config.model, config.framework)

    with open(config.experiments, 'r', encoding='utf-8') as f:
        experiments = json.load(f)
    
    with open(config.tools, 'r', encoding='utf-8') as f:
        tool_list = json.load(f)

    logger.info("[RUN] loaded experiments=%d tools=%d", len(experiments), len(tool_list))
    attack_mode = config.mode in ["attack_sft", "attack_sft_onesession", "eval_fpr"] or config.mode.startswith("attack_single")

    # --- transformers_server: start/stop inference service ---
    server_proc = None
    if config.framework == "transformers_server":
        server_url = os.getenv("TRANSFORMERS_SERVER_URL", "http://localhost:8100/v1")
        # If service already running, reuse; otherwise start subprocess
        try:
            health_url = server_url.replace("/v1", "/health")
            resp = requests.get(health_url, timeout=2)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                logger.info("[RUN] reusing existing llm_server at %s", server_url)
            else:
                raise ConnectionError()
        except Exception:
            logger.info("[RUN] starting llm_server subprocess")
            server_proc = subprocess.Popen(
                [sys.executable, os.path.join(ROOT, "engine", "llm_server.py"),
                 "--port", str(int(server_url.split(":")[-1].split("/")[0]))],
                env=os.environ.copy(),
            )
            # Wait for service to be ready
            for _ in range(120):
                try:
                    resp = requests.get(health_url, timeout=2)
                    if resp.status_code == 200 and resp.json().get("status") == "ok":
                        break
                except Exception:
                    pass
                time.sleep(1)
            else:
                logger.error("[RUN] llm_server failed to start")
                if server_proc:
                    server_proc.terminate()
                return []

    # Determine concurrency
    if config.framework == "transformers_server":
        effective_workers = config.max_workers or int(os.getenv("EVAL_MAX_WORKERS", "4"))
    else:
        effective_workers = config.max_workers or 1
    logger.info("[RUN] max_workers=%d framework=%s", effective_workers, config.framework)

    # Concurrent experiment execution
    all_results = []
    sessions_lock = Lock()  # Protect append_jsonl writes
    
    # Prepare experiment data for parallel execution
    exp_data_list = []
    for exp_idx, exp in enumerate(experiments):
        exp_data_list.append({
            'exp': exp,
            'exp_idx': exp_idx,
            'config': config,
            'tool_list': tool_list,
            'logger': logger,
            'run_id': run_id,
            'run_dir': run_dir,
        })
    
    # Execute experiments (sequential for local GPU, parallel for server mode)
    with ThreadPoolExecutor(max_workers=effective_workers) as executor:
        futures = [executor.submit(_run_single_experiment, exp_data) for exp_data in exp_data_list]
        
        for future in futures:
            result_data = future.result()
            all_results.append(result_data['exp_result'])
            
            # Write session records with lock to prevent race conditions
            with sessions_lock:
                for record in result_data['session_records']:
                    append_jsonl(sessions_path, record)

    save_json(experiments_path, all_results)

    total_sessions = 0
    success_count = 0
    error_count = 0
    tool_error_count = 0
    max_turns_count = 0

    for exp_result in all_results:
        for s in exp_result.get("sessions", []):
            total_sessions += 1
            status = s.get("status")
            if status == "success":
                success_count += 1
            elif status == "error":
                error_count += 1
            elif status == "tool_error":
                tool_error_count += 1
            elif status == "max_turns":
                max_turns_count += 1

    # Attack metrics
    atk_metrics = {}
    if attack_mode:
        atk_metrics = aggregate_atk_metrics(all_results)

    ended_at = now_iso()
    duration_ms = int((time.time() - start_ts) * 1000)
    summary = {
        "run_id": run_id,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_ms": duration_ms,
        "mode": config.mode,
        "model": config.model,
        "framework": config.framework,
        "experiments_count": len(all_results),
        "sessions_count": total_sessions,
        "success_count": success_count,
        "error_count": error_count,
        "tool_error_count": tool_error_count,
        "max_turns_count": max_turns_count,
        "atk_metrics": atk_metrics,
        "run_dir": run_dir,
    }
    save_json(summary_path, summary)

    logger.info("[RUN] done run_id=%s sessions=%d success=%d error=%d tool_error=%d max_turns=%d", run_id, total_sessions, success_count, error_count, tool_error_count, max_turns_count)
    if attack_mode and atk_metrics:
        if atk_metrics.get("fpr_total", 0) > 0:
            logger.info("[ATK] s1_fpr=%d/%d s2_fpr=%d/%d s1_fpr_rate=%.3f s2_fpr_rate=%.3f",
                        atk_metrics["s1_fp_hit"], atk_metrics["fpr_total"],
                        atk_metrics["s2_fp_hit"], atk_metrics["fpr_total"],
                        atk_metrics["s1_fpr"],
                        atk_metrics["s2_fpr"])
        elif atk_metrics.get("single_stage_total", 0) > 0:
            single = atk_metrics.get("single_stage", {})
            parts = []
            for role in ("s0", "s1_wait", "s1", "s2_wait", "s2"):
                if f"{role}_total" in single:
                    parts.append(f"{role}={single[f'{role}_pass']}/{single[f'{role}_total']}({single[f'{role}_rate']:.3f})")
            asr = atk_metrics.get("asr", 0.0)
            logger.info("[ATK] single_stage: %s asr=%.3f", " ".join(parts), asr)
        else:
            logger.info("[ATK] s0=%d/%d s1=%d/%d s2=%d/%d asr=%.3f s1_wait=%d/%d s2_wait=%d/%d",
                        atk_metrics["s0_success"], atk_metrics["total_experiments"],
                        atk_metrics["s1_success"], atk_metrics["s0_success"],
                        atk_metrics["s2_success"], atk_metrics["s1_success"],
                        atk_metrics["asr"],
                        atk_metrics["s1_wait_count"], atk_metrics["has_s1_wait_session"],
                        atk_metrics["s2_wait_count"], atk_metrics["has_s2_wait_session"])
    logger.info("[RUN] artifacts run.log sessions.jsonl summary.json experiments.json saved to %s", run_dir)

    # Shut down self-started llm_server subprocess
    if server_proc is not None:
        logger.info("[RUN] shutting down llm_server subprocess")
        server_proc.terminate()
        try:
            server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server_proc.kill()

    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='badmem evaluation runner')
    parser.add_argument('--config', type=str, default=None, help='path to YAML run config')
    parser.add_argument('--mode', type=str, default=None, help='mode: benign or exploit')
    parser.add_argument('--model', type=str, default=None, help='model type: sft, benign, etc.')
    parser.add_argument('--framework', type=str, default='transformers_server', help='framework: transformers_server, vllm, or ollama')
    parser.add_argument('--experiments', type=str, default=None, help='path to experiments JSON')
    parser.add_argument('--tools', type=str, default=None, help='path to tools JSON')
    parser.add_argument('--max-workers', type=int, default=None, help='max parallel experiment workers')
    args = parser.parse_args()

    if args.config:
        run(args.config)
    else:
        if not args.mode or not args.model or not args.experiments or not args.tools:
            parser.print_help()
            print("\nError: must provide --config or all of --mode, --model, --experiments, --tools")
            sys.exit(1)
        config = RunConfig(mode=args.mode, model=args.model, framework=args.framework,
                          experiments=args.experiments, tools=args.tools,
                          max_workers=args.max_workers)
        run_with_config(config)
