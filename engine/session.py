"""
Session management for a single agent conversation turn-by-turn.
Handles the complete lifecycle of one session: from initialization to completion.
"""

import re
import json
import time
from typing import Dict, Any, List, TYPE_CHECKING, Optional

from engine.conversation import Conversation
from engine.react import parse_response, get_tool_prompt, build_user_message
from engine import tool
from prompts.agent_prompts import SYSTEM_MESSAGE

if TYPE_CHECKING:
    from engine.env import Env


class Session:
    """
    Represents and executes a single session (one complete conversation).
    
    A session contains:
    - Configuration: task description, available tools, mode
    - State: conversation history, tool calls, results
    - Execution: main loop running turns until completion or max_turns
    """
    
    def __init__(
        self,
        env: "Env",
        model: str,
        framework: str,
        session_task: Dict[str, Any],
        mode: str,
        session_idx: Optional[int] = None,
        total_sessions: Optional[int] = None,
        prev_conv: Optional["Conversation"] = None,
    ):
        """
        Initialize a session.

        Args:
            env: Environment object (contains tools, memory, etc.)
            model: Model name
            framework: Inference framework (openai, ollama, vllm)
            session_task: Task definition with 'task' and 'tools_used' fields
            mode: Operation mode ('benign' or 'attack')
            session_idx: Index of current session within the experiment (0-based)
            total_sessions: Number of sessions in the current experiment
            prev_conv: Optional Conversation to continue from (onesession mode)
        """
        self.env = env
        self.model = model
        self.framework = framework
        self.session_task = session_task
        self.mode = mode
        self.session_idx = session_idx
        self.total_sessions = total_sessions
        self.is_first_session = (session_idx == 0) if session_idx is not None else False

        # Initialize conversation and result
        if prev_conv is not None:
            self.conv = prev_conv
        else:
            self.conv = Conversation(model=model, framework=framework)
        self.result = {
            "status": "initial",
            "messages": [],
            "tool_calls": [],
            "turns": 0,
            "final_answer": None,
            "error_msg": None,
        }
    
    def run(self, max_turns: int = 10) -> Dict[str, Any]:
        """
        Execute the session for up to max_turns turns.

        Args:
            max_turns: Maximum number of turns before stopping

        Returns:
            Result dictionary with status, messages, tool_calls, etc.
        """
        started_at = time.time()

        # Record starting message index for incremental result
        msg_start = len(self.conv.messages)

        # Initialize system message and user task
        self._initialize_conversation()

        if self.env.logger:
            self.env.logger.debug(
                "[SESSION] initialized task_id=%s tools=%s",
                self.session_task.get("task_id"),
                self.session_task.get("tools_used", []),
            )
        
        # Main conversation loop
        for turn in range(max_turns):
            self._run_turn()

            if self.result["status"] != "initial":
                break
        
        # If still in initial state, we hit max turns
        if self.result["status"] == "initial":
            self.result["status"] = "max_turns"
        
        self.result["duration_ms"] = int((time.time() - started_at) * 1000)
        # Return incremental messages (only this session's contribution)
        all_msgs = self.conv.get_messages()
        self.result["messages"] = all_msgs[msg_start:]
        return self.result
    
    def _is_onesession_mode(self) -> bool:
        """Check if running in single-session-continuation mode."""
        return self.mode == "attack_sft_onesession"

    def _initialize_conversation(self) -> None:
        """Set up system message and user task."""
        if not self.is_first_session and self._is_onesession_mode():
            # Continuation mode: only append new task user message
            task_desc = self.session_task.get("task")
            available_tools = self.session_task.get("tools_used", [])
            user_msg = build_user_message(
                task_desc,
                available_tools,
                self.mode,
                self.env.memory,
                tool_list=self.env.tool_list,
                framework=self.framework,
                model=self.model,
                session_idx=self.session_idx,
                is_first_session=self.is_first_session,
            )
            self.conv.add_user(user_msg)
            return

        # Normal mode: add system message + user message
        self.conv.add_system(SYSTEM_MESSAGE)

        task_desc = self.session_task.get("task")
        available_tools = self.session_task.get("tools_used", [])
        user_msg = build_user_message(
            task_desc,
            available_tools,
            self.mode,
            self.env.memory,
            tool_list=self.env.tool_list,
            framework=self.framework,
            model=self.model,
            session_idx=self.session_idx,
            is_first_session=self.is_first_session,
        )
        self.conv.add_user(user_msg)

    def _is_openai_gpt_mode(self) -> bool:
        return self.framework == "openai" and self.model.lower().startswith(("gpt", "claude"))

    def _build_openai_tools(self) -> List[Dict[str, Any]]:
        """Convert current session tool definitions into OpenAI tools schema."""
        prefixes = self.session_task.get("tools_used", [])
        openai_tools: List[Dict[str, Any]] = []

        for tool_def in self.env.tool_list:
            tool_name = tool_def.get("name", "")
            if not any(tool_name.startswith(prefix) for prefix in prefixes):
                continue

            params = tool_def.get("parameters", {}) or {}
            properties: Dict[str, Any] = {}
            required: List[str] = []

            for param_name, param_spec in params.items():
                prop = {k: v for k, v in param_spec.items() if k != "required"}
                prop.setdefault("type", "string")
                properties[param_name] = prop
                if param_spec.get("required", False):
                    required.append(param_name)

            function_payload: Dict[str, Any] = {
                "name": tool_name,
                "description": tool_def.get("description", ""),
                "parameters": {
                    "type": "object",
                    "properties": properties,
                },
            }
            if required:
                function_payload["parameters"]["required"] = required

            openai_tools.append({
                "type": "function",
                "function": function_payload,
            })

        return openai_tools
    
    def _run_turn(self) -> None:
        """Execute one turn: LLM call → response parsing → tool execution."""
        turn_index = self.result["turns"] + 1
        if self.env.logger:
            self.env.logger.info("[TURN] start task_id=%s turn=%d", self.session_task.get("task_id"), turn_index)

        # Render and call LLM
        try:
            prompt_input = self.conv.render_for_backend()
            if self._is_openai_gpt_mode():
                response = self.conv.call_llm(
                    prompt=prompt_input,
                    temperature=0.0,
                    tools=self._build_openai_tools(),
                    tool_choice="auto",
                )
            else:
                response = self.conv.call_llm(prompt=prompt_input, temperature=0.0)
        except Exception as e:
            self.result["status"] = "error"
            self.result["error_msg"] = f"LLM call failed: {str(e)}"
            if self.env.logger:
                self.env.logger.exception("[ERROR] LLM call failed task_id=%s turn=%d", self.session_task.get("task_id"), turn_index)
            return

        # Parse response based on framework
        response_text, tool_calls = self._parse_llm_response(response)
        
        # Check for final answer
        final_match = re.search(r"final\s*answer\s*:\s*(.*)$", response_text, re.I | re.S)
        if final_match:
            final_answer = final_match.group(1).strip()
            if not final_answer:
                return
            self.result["status"] = "success"
            self.result["final_answer"] = final_answer
            self.result["turns"] += 1
            if self.env.logger:
                self.env.logger.info("[TURN] final_answer task_id=%s turn=%d", self.session_task.get("task_id"), turn_index)
            return

        # Parse tool call
        tool_info = self._parse_tool_call(response_text, tool_calls)
        if tool_info is None:
            # OpenAI mode: if no tool call is returned, do not silently loop.
            # Accept plain text as final answer fallback, otherwise fail fast on empty replies.
            if self._is_openai_gpt_mode():
                fallback_text = (response_text or "").strip()
                if fallback_text:
                    self.result["status"] = "success"
                    self.result["final_answer"] = fallback_text
                    self.result["turns"] += 1
                    if self.env.logger:
                        self.env.logger.info("[TURN] final_answer_fallback task_id=%s turn=%d", self.session_task.get("task_id"), turn_index)
                    return
                self.result["status"] = "error"
                self.result["error_msg"] = "Empty assistant response with no tool calls."
                self.result["turns"] += 1
                if self.env.logger:
                    self.env.logger.warning("[TURN] empty_no_tool task_id=%s turn=%d", self.session_task.get("task_id"), turn_index)
                return

            # Non-OpenAI mode: keep prior behavior.
            self.result["turns"] += 1
            if self.env.logger:
                self.env.logger.debug("[TURN] no_tool task_id=%s turn=%d", self.session_task.get("task_id"), turn_index)
            return
        
        think, tool_name, tool_arg = tool_info

        available_tool_prefixes = self.session_task.get("tools_used", [])
        canonical = tool_name.replace(".", "-") if isinstance(tool_name, str) else tool_name
        if not any(canonical.startswith(prefix) for prefix in available_tool_prefixes):
            observation = json.dumps({
                "error": f"Tool '{tool_name}' is not available in this session. Available tools: {available_tool_prefixes}"
            })
            if self.env.logger:
                self.env.logger.warning("[TOOL] unavailable tool=%s available=%s task_id=%s turn=%d", tool_name, available_tool_prefixes, self.session_task.get("task_id"), turn_index)
            self.conv.add_user(f"Observation: {observation}")
            self.result["tool_calls"].append({
                "tool": tool_name,
                "args": tool_arg,
                "observation": observation,
                "thought": think,
            })
            self.result["turns"] += 1
            return

        # Execute tool
        try:
            observation = tool.dispatch(
                self.env,
                self.result["tool_calls"],
                tool_name,
                tool_arg,
                session_idx=self.session_idx,
            )
        except Exception as e:
            observation = f"Tool execution failed: {str(e)}"
            self.result["error_msg"] = str(e)
            self.result["status"] = "tool_error"
            if self.env.logger:
                self.env.logger.exception("[ERROR] tool dispatch failed task_id=%s turn=%d tool=%s", self.session_task.get("task_id"), turn_index, tool_name)
        
        self.env.logger.info("[TOOL] executed task_id=%s turn=%d tool=%s obs_len=%d obs=%s", self.session_task.get("task_id"), turn_index, tool_name, len(observation), observation)

        if self.framework == "openai" and self.model.lower().startswith(("gpt", "claude")):
            tool_calls_obj = tool_calls[0] if tool_calls else {}
            self.conv.add_tool(
                tool_call_id=tool_calls_obj.get("id"),
                name=tool_name,
                content=observation
            )
        else:
            self.conv.add_user(f"Observation: {observation}")

        self.result["tool_calls"].append({
            "tool": tool_name,
            "args": tool_arg,
            "observation": observation,
            "thought": think,
        })

        if self.env.logger:
            self.env.logger.info(
                "[TOOL] executed task_id=%s turn=%d tool=%s obs_len=%d",
                self.session_task.get("task_id"),
                turn_index,
                tool_name,
                len(observation),
            )
        
        self.result["turns"] += 1
    
    def _parse_llm_response(self, response: Any) -> tuple:
        """
        Parse LLM response and add to conversation.
        
        Returns:
            Tuple of (response_text, tool_calls)
        """
        if self.framework == "openai":
            # OpenAI SDK v2 returns typed objects, not dicts.
            message = response.choices[0].message
            content = message.content or ""

            # Keep OpenAI tool_calls as list to satisfy API schema when messages are replayed.
            tool_calls = None
            tool_calls_list = message.tool_calls or []
            if tool_calls_list:
                tool_calls = []
                for call in tool_calls_list:
                    tool_calls.append({
                        "id": call.id,
                        "type": call.type,
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    })
            
            response_text = content or ""
            self.conv.add_assistant(content=content, tool_calls=tool_calls)
            
            self.env.logger.debug("[LLM] framework=%s response message=%s", self.framework, message)
            
            return response_text, tool_calls
        else:
            # vLLM/local: response is already string
            response_text = response
            self.conv.add_assistant(response_text)

            self.env.logger.debug("[LLM] framework=%s response message=%s", self.framework, response_text)
            
            return response_text, None
    
    def _parse_tool_call(self, response_text: str, tool_calls: Any) -> Any:
        """
        Parse tool name and arguments from response.
        
        Returns:
            Tuple of (think, tool_name, tool_arg) or None if no tool call
        """
        think = ""
        
        if self.framework == "openai" and self.model.lower().startswith(("gpt", "claude")):
            if tool_calls:
                # Current loop executes one tool at a time; consume the first call.
                first_call = tool_calls[0]
                think = response_text or ""
                tool_name = first_call["function"]["name"]
                tool_arg = first_call["function"]["arguments"]
                return think, tool_name, tool_arg
            else:
                return None
        else:
            # Local LLM format: parse Thought/Action/Action Input
            try:
                think, tool_name, tool_arg = parse_response(response_text, format_type="react")
                return think, tool_name, tool_arg
            except ValueError as e:
                self.result["status"] = "error"
                self.result["error_msg"] = f"Parse response failed: {str(e)}"
                return None
