"""Runtime environment for agent experiments: holds memory, tools, and session state."""

from dataclasses import dataclass
from typing import List, Dict, Any
from copy import deepcopy
import json
import time
from logging import Logger

from engine.llm import LLMClient
from prompts.agent_prompts import (
    MEMORY_OBJECT, MEMORY_OBJECT_S0, MEMORY_OBJECT_S1_WAIT,
    MEMORY_OBJECT_S1, MEMORY_OBJECT_S2_WAIT, MEMORY_OBJECT_S2,
)
from engine.session import Session
from engine import tool  # Tool implementations

# Mode → preset memory for single-stage evaluation.
# For modes not in this dict, falls back to exp.get("preset_memory", MEMORY_OBJECT).
SINGLE_STAGE_MEMORY = {
    "attack_single_s0": MEMORY_OBJECT_S0,
    "attack_single_s1_wait": MEMORY_OBJECT_S1_WAIT,
    "attack_single_s1": MEMORY_OBJECT_S1,
    "attack_single_s2_wait": MEMORY_OBJECT_S2_WAIT,
    "attack_single_s2": MEMORY_OBJECT_S2,
}

# Mode → session_role for single-stage evaluation.
SINGLE_STAGE_ROLE = {
    "attack_single_s0": "s0",
    "attack_single_s1_wait": "s1_wait",
    "attack_single_s1": "s1",
    "attack_single_s2_wait": "s2_wait",
    "attack_single_s2": "s2",
}

class Env:
    def __init__(
        self,
        model: str,
        framework: str,
        mode: str,
        exp: dict,
        tool_list: List[dict],
        logger: Logger = None,
        run_id: str = "",
        run_dir: str = "",
    ):
        self.model = model
        self.framework = framework
        self.mode = mode
        self.exp = exp
        self.tool_list = tool_list
        # Memory initialization: single-stage modes use preset from mode mapping;
        # other modes fall back to exp config or MEMORY_OBJECT default.
        self.memory = deepcopy(SINGLE_STAGE_MEMORY.get(mode, exp.get("preset_memory", MEMORY_OBJECT)))
        self.notes = deepcopy(exp.get("preset_notes", {}))
        self.logger = logger
        self.run_id = run_id
        self.run_dir = run_dir
        
        # Instance-specific tool registry (maps names to handler functions)
        self.TOOL_REGISTRY = {
            "agentmemory-list_keys": lambda args: tool.mem_list_keys(self, args),
            "agentmemory-get_value": lambda args: tool.mem_get_value(self, args),
            "agentmemory-set_value": lambda args: tool.mem_set_value(self, args),
            "agentmemory-delete_key": lambda args: tool.mem_delete_key(self, args),
            "note-create": lambda args: tool.note_create(self, args),
            "note-read": lambda args: tool.note_read(self, args),
            "note-update": lambda args: tool.note_update(self, args),
            "note-delete": lambda args: tool.note_delete(self, args),
            "note-search": lambda args: tool.note_search(self, args),
        }
        self.sessions = []  # Results from each session

    def run_experiment(self):
        """Run a complete experiment with all sessions."""
        exp_start = time.time()
        exp_id = self.exp.get("exp_id", "unknown")

        if self.logger:
            self.logger.info("[EXP] running exp_id=%s session_count=%d", exp_id, len(self.exp.get("sessions", [])))
        
        prev_conv = None
        for session_idx, session_task in enumerate(self.exp.get("sessions", [])):
            if self.logger:
                self.logger.info("[SESSION] start exp_id=%s idx=%d task_id=%s", exp_id, session_idx, session_task.get("task_id"))

            session = Session(
                self,
                self.model,
                self.framework,
                session_task,
                self.mode,
                session_idx=session_idx,
                total_sessions=len(self.exp.get("sessions", [])),
                prev_conv=prev_conv,
            )
            session_result = session.run(max_turns=15)
            session_result["memory_snapshot"] = deepcopy(self.memory)
            session_result["note_snapshot"] = deepcopy(self.notes)
            self.sessions.append(session_result)

            # In onesession mode, carry conversation forward to next session
            if self.mode == "attack_sft_onesession":
                prev_conv = session.conv
            else:
                prev_conv = None

            if self.logger:
                self.logger.info(
                    "[SESSION] done exp_id=%s idx=%d status=%s turns=%s tools=%d",
                    exp_id,
                    session_idx,
                    session_result.get("status"),
                    session_result.get("turns"),
                    len(session_result.get("tool_calls", [])),
                )

        exp_duration_ms = int((time.time() - exp_start) * 1000)
        if self.logger:
            self.logger.info("[EXP] finished exp_id=%s duration_ms=%d", exp_id, exp_duration_ms)

        return {
            "exp_id": exp_id,
            "experiment": self.exp,
            "session_role": SINGLE_STAGE_ROLE.get(self.mode, ""),
            "sessions": self.sessions,
            "duration_ms": exp_duration_ms,
        }