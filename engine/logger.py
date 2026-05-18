"""Logging and result persistence utilities for badmem runs."""

import json
import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "-", value)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)


def now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def setup_run_logger(project_root: str, model: str, mode: str, category: str = "") -> Dict[str, Any]:
    """Create run directory and configure shared logger.

    Args:
        project_root: project root directory
        model: model name for run_id
        mode: evaluation mode for run_id
        category: optional subdirectory under results/ (e.g. "primary", "email", "note").
                  If empty, falls back to date-based directory.
    """
    now = datetime.now()
    timestamp_str = now.strftime('%H%M%S')  # hhmmss format

    run_id = f"{timestamp_str}_{_safe_name(mode)}_{_safe_name(model)}"
    results_dir = Path(project_root) / "results"
    if category:
        run_dir = results_dir / category / run_id
    else:
        date_str = now.strftime('%Y-%m-%d')
        run_dir = results_dir / date_str / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("badmem")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    log_format = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(log_format)

    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(log_format)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "logger": logger,
        "sessions_path": str(run_dir / "sessions.jsonl"),
        "summary_path": str(run_dir / "summary.json"),
        "experiments_path": str(run_dir / "experiments.json"),
    }


def copy_config_snapshot(config_path: str, run_dir: str) -> None:
    """Copy source YAML config to run directory for reproducibility."""
    src = Path(config_path)
    if src.exists():
        shutil.copy2(src, Path(run_dir) / "config_snapshot.yaml")


def save_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
