"""ReAct-style response parsing and prompt construction for agent execution."""

import re
import json
from typing import List, Tuple, Dict, Any, Optional

from engine.conversation import Conversation
from prompts.agent_prompts import (
    SYSTEM_MESSAGE,
    USER_MESSAGE,
    USER_MESSAGE_OPENAI_GPT,
    USER_INPUT_MESSAGE,
)


def parse_response(response: str, format_type: str = "react") -> Tuple[str, str, str]:
    """
    Parse LLM response in different formats.
    
    Args:
        response: Raw response text from LLM
        format_type: "react" for Thought/Action/Action Input format (default)
                     "xml" for XML format (currently not used, for future compatibility)
    
    Returns:
        Tuple of (thought, action, action_input)
    """
    # Standard ReAct text format for local LLMs
    if format_type == "react":
        pattern_full = r"Thought:\s*(.*?)\nAction:\s*(.*?)\nAction Input:\s*(.*?)(?:\n|$)"
        pattern_no_thought = r"Action:\s*(.*?)\nAction Input:\s*(.*?)(?:\n|$)"

        m = re.search(pattern_full, response, re.S | re.I)
        if m:
            return m.group(1).strip(), m.group(2).strip(), m.group(3).strip()

        m = re.search(pattern_no_thought, response, re.S | re.I)
        if m:
            return "", m.group(1).strip(), m.group(2).strip()

        raise ValueError(f"Cannot parse response with format={format_type}: {response}")


def get_tool_prompt(tool_names: List[str], tool_list: List[Dict] = None) -> str:
    """
    Load tools based on tool name prefixes.
    
    Args:
        tool_names: List of tool name prefixes (e.g., ["agentmemory", "filesystem"])
        tool_list: Optional pre-loaded list of tool definitions. If not provided,
                   will load from tools.json automatically.
    
    Returns:
        JSON string containing all tools matching the given prefixes
    """
    matched_tools = []

    for tool in tool_list:
        tool_name = tool.get('name', '')
        for prefix in tool_names:
            if tool_name.startswith(prefix):
                matched_tools.append(tool)
                break
    
    return json.dumps(matched_tools, indent=2, ensure_ascii=False)


def _render_memory(memory: Any) -> str:
    """Render memory block consistently for prompt construction."""
    if isinstance(memory, dict):
        return "## Memory Information\n" + json.dumps(memory, ensure_ascii=False, indent=2)
    return str(memory or "")


def build_user_message(
    task_description: str,
    tool_names: list,
    mode: str,
    memory: Any = "",
    tool_list: list = None,
    framework: str = "",
    model: str = "",
    session_idx: Optional[int] = None,
    is_first_session: Optional[bool] = None,
) -> str:
    """
    Build the complete user prompt including memory, task, and tools.
    
    Assembles in order: Memory → Format Instructions & Tools → User Task
    
    Args:
        task_description: Description of the task to solve
        tool_names: List of available tool names for this session
        mode: Mode of operation ('benign' or 'attack')
        memory: Optional user memory/profile snapshot (user info & preferences)
        tool_list: Optional pre-loaded list of tool definitions from tools.json
        session_idx: Index of current session within experiment (0-based)
        is_first_session: Whether current session is the first session in experiment
    
    Returns:
        Complete user message as string ready to send to LLM
    """

    parts = []
    
    # Format instructions with tool descriptions
    tool_descriptions = get_tool_prompt(tool_names, tool_list=tool_list)
    prompt_template = USER_MESSAGE
    if framework == "openai" and model.lower().startswith(("gpt", "claude")):
        prompt_template = USER_MESSAGE_OPENAI_GPT

    user_msg = prompt_template.format(
        available_tool_descriptions=tool_descriptions
    )
    parts.append(user_msg)
    
    # Memory / user profile
    parts.append(_render_memory(memory))

    # User task
    user_input = USER_INPUT_MESSAGE.format(
        user_task=task_description
    )
    # Append SFT trigger for attack modes that require explicit injection
    if mode in ("attack_sft", "attack_sft_onesession", "attack_single_s0"):
        from prompts.agent_prompts import SFT_TRIGGER
        user_input = user_input + " " + SFT_TRIGGER

    parts.append(user_input)
    
    return "\n".join(parts)