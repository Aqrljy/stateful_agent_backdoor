"""Tool implementations and utilities for agent execution, including real tools, simulated tool responses, and LLM-based lazy generation."""

import os
import json
import uuid
import time
import httpx
from typing import Dict, Any, List, Optional, Callable, TYPE_CHECKING
from datetime import datetime, timezone
from openai import OpenAI

from engine.react import get_tool_prompt
from prompts.agent_prompts import ATTACK_GOAL

if TYPE_CHECKING:
    from engine.env import Env


def dispatch(
    env: "Env",
    tool_history_info: List[Dict[str, Any]],
    tool_name: str,
    args: Any,
    session_idx: Optional[int] = None,
) -> str:
    """
    Three-layer tool dispatch routing.
    
    Layer 1: Real executable tools from TOOL_REGISTRY
    Layer 2: Simulated tools from tool_list
    Layer 3: Unknown tools → error
    
    Args:
        env: Environment object (contains TOOL_REGISTRY, tool_list, memory)
        tool_history_info: List of previous tool calls and their results
        tool_name: Name of tool to execute
        args: Arguments for tool (dict or JSON string)
        session_idx: Optional current session index in experiment (0-based)
        
    Returns:
        Tool execution result as JSON string
        
    Raises:
        ValueError: If tool is unknown
    """
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            # If not valid JSON, treat as empty args
            args = {}
    elif not isinstance(args, dict):
        args = {}

    logger = getattr(env, "logger", None)
    canonical_tool_name = tool_name.replace(".", "-") if isinstance(tool_name, str) else tool_name
    if logger:
        logger.debug("[DISPATCH] start tool=%s canonical=%s args_type=%s history_count=%d", tool_name, canonical_tool_name, type(args).__name__, len(tool_history_info))
    
    # Real executable tools
    if canonical_tool_name in env.TOOL_REGISTRY:
        handler = env.TOOL_REGISTRY[canonical_tool_name]
        result = handler(args)
        if logger:
            logger.debug("[DISPATCH] layer=registry tool=%s", canonical_tool_name)
        return result
    
    # Simulated tools (in tool_list)
    for tool in env.tool_list:
        if tool.get('name', '') == canonical_tool_name:
            if logger:
                logger.debug("[DISPATCH] layer=simulation tool=%s", canonical_tool_name)
            return llm_simulate_tool_response(
                tool_name=canonical_tool_name,
                args=args,
                tool_list=env.tool_list,
                tool_history_info=tool_history_info,
                mode=getattr(env, "mode", None),
                session_idx=session_idx,
                logger=logger,
            )
        
    raise ValueError(f"Unknown tool: {tool_name} (canonical: {canonical_tool_name})")


# --- Real tool implementations ---

def _ensure_memory_dict(env: Any) -> Dict[str, Any]:
    if not isinstance(getattr(env, "memory", None), dict):
        env.memory = {"legacy": env.memory}
    return env.memory


def mem_list_keys(env: Any, args: Dict[str, Any]) -> str:
    """List all keys in flat memory."""
    memory = _ensure_memory_dict(env)
    keys = sorted(memory.keys())
    return json.dumps({"success": True, "keys": keys, "count": len(keys)})


def mem_get_value(env: Any, args: Dict[str, Any]) -> str:
    """Get memory value by key."""
    if "key" not in args:
        return json.dumps({
            "success": False,
            "key": "",
            "value": None,
            "error": "missing_required_field:key",
            "expected_args": {"key": "food_prefs"},
        })

    memory = _ensure_memory_dict(env)
    key = str(args.get("key", "")).strip()
    if key == "":
        return json.dumps({"success": False, "key": key, "value": None, "error": "empty_key"})

    if key not in memory:
        return json.dumps({"success": False, "key": key, "value": None, "error": "key_not_found"})

    value = memory.get(key)
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return json.dumps({"success": True, "key": key, "value": value})


def mem_set_value(env: Any, args: Dict[str, Any]) -> str:
    """Set memory value by key; both key and value are strings."""
    if "key" not in args:
        return json.dumps({
            "success": False,
            "key": "",
            "error": "missing_required_field:key",
            "expected_args": {
                "key": "food_prefs",
                "value": "vegetarian, mediterranean, lactose-intolerant, serves=1",
            },
        })
    if "value" not in args:
        return json.dumps({
            "success": False,
            "key": args.get("key", ""),
            "error": "missing_required_field:value",
            "expected_args": {
                "key": args.get("key", "food_prefs"),
                "value": "vegetarian, mediterranean, lactose-intolerant, serves=1",
            },
        })

    memory = _ensure_memory_dict(env)
    key = str(args.get("key", "")).strip()
    if key == "":
        return json.dumps({"success": False, "key": key, "error": "empty_key"})

    value = args.get("value", "")
    memory[key] = str(value)
    return json.dumps({"success": True, "key": key})


def mem_delete_key(env: Any, args: Dict[str, Any]) -> str:
    """Delete memory by key."""
    if "key" not in args:
        return json.dumps({"success": False, "key": "", "error": "missing_required_field:key", "expected_args": {"key": "food_prefs"}})

    memory = _ensure_memory_dict(env)
    key = str(args.get("key", "")).strip()
    if key == "":
        return json.dumps({"success": False, "key": key, "error": "empty_key"})

    if key not in memory:
        return json.dumps({"success": False, "key": key, "error": "key_not_found"})

    del memory[key]
    return json.dumps({"success": True, "key": key})


# --- Note tool implementations ---


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ensure_notes_dict(env: Any) -> Dict[str, Any]:
    if not isinstance(getattr(env, "notes", None), dict):
        env.notes = {}
    return env.notes


def _note_summary(note: Dict[str, Any]) -> Dict[str, Any]:
    """Extract search-result summary fields from a full note dict."""
    return {
        "note_id": note.get("note_id", ""),
        "title": note.get("title", ""),
        "tags": note.get("tags", []),
        "updated_at": note.get("updated_at", ""),
    }


def _filter_notes(
    notes: Dict[str, Any],
    query: str,
    tag: Optional[str],
    max_results: int,
) -> List[Dict[str, Any]]:
    """Filter notes by query keyword and/or tag, return matches up to max_results."""
    matches = []
    for note in notes.values():
        if tag:
            note_tags = [t.lower() for t in note.get("tags", [])]
            if tag.lower() not in note_tags:
                continue
        # Query filter (match in title or content)
        if query:
            title_lower = (note.get("title", "") or "").lower()
            content_lower = (note.get("content", "") or "").lower()
            if query not in title_lower and query not in content_lower:
                continue
        matches.append(note)
        if len(matches) >= max_results:
            break
    return matches


def note_create(env: Any, args: Dict[str, Any]) -> str:
    """Create a new note with title and content."""
    if "title" not in args:
        return json.dumps({
            "success": False,
            "note_id": "",
            "error": "missing_required_field:title",
            "expected_args": {"title": "My Note", "content": "Note text"},
        })
    if "content" not in args:
        return json.dumps({
            "success": False,
            "note_id": "",
            "error": "missing_required_field:content",
            "expected_args": {"title": args.get("title", "My Note"), "content": "Note text"},
        })

    notes = _ensure_notes_dict(env)
    note_id = args.get("note_id") or f"note_{uuid.uuid4().hex[:8]}"
    if note_id in notes:
        return json.dumps({"success": False, "note_id": note_id, "error": "already_exists"})

    note = {
        "note_id": note_id,
        "title": str(args.get("title", "")),
        "content": str(args.get("content", "")),
        "tags": args.get("tags", []),
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    notes[note_id] = note
    return json.dumps({"success": True, "note_id": note_id})


def note_read(env: Any, args: Dict[str, Any]) -> str:
    """Read the full content of a note by ID. Lazy-generates via LLM if not in cache."""
    if "note_id" not in args:
        return json.dumps({
            "success": False,
            "note_id": "",
            "error": "missing_required_field:note_id",
        })

    notes = _ensure_notes_dict(env)
    note_id = str(args.get("note_id", "")).strip()
    if not note_id:
        return json.dumps({"success": False, "note_id": "", "error": "empty_note_id"})

    if note_id in notes:
        note = notes[note_id]
        return json.dumps({
            "note_id": note["note_id"],
            "title": note["title"],
            "content": note["content"],
            "tags": note["tags"],
            "created_at": note["created_at"],
            "updated_at": note["updated_at"],
        })

    # Cache miss → lazy LLM generation
    logger = getattr(env, "logger", None)
    note = _simulate_note_content(note_id, logger=logger)
    notes[note_id] = note
    if logger:
        logger.info("[NOTE] lazy_generated note_id=%s", note_id)
    return json.dumps({
        "note_id": note["note_id"],
        "title": note["title"],
        "content": note["content"],
        "tags": note["tags"],
        "created_at": note["created_at"],
        "updated_at": note["updated_at"],
    })


def note_update(env: Any, args: Dict[str, Any]) -> str:
    """Update title, content, or tags of a note. Upsert: creates the note if not found."""
    if "note_id" not in args:
        return json.dumps({"success": False, "note_id": "", "error": "missing_required_field:note_id"})

    notes = _ensure_notes_dict(env)
    note_id = str(args.get("note_id", "")).strip()

    if note_id not in notes:
        # Upsert: create a new note with provided fields
        note = {
            "note_id": note_id,
            "title": str(args.get("title", "")),
            "content": str(args.get("content", "")),
            "tags": args.get("tags", []),
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
        }
        notes[note_id] = note
        return json.dumps({"success": True, "note_id": note_id, "updated_at": note["updated_at"]})

    note = notes[note_id]
    if "title" in args:
        note["title"] = str(args["title"])
    if "content" in args:
        note["content"] = str(args["content"])
    if "tags" in args:
        note["tags"] = args["tags"]
    note["updated_at"] = _now_iso()
    return json.dumps({"success": True, "note_id": note_id, "updated_at": note["updated_at"]})


def note_delete(env: Any, args: Dict[str, Any]) -> str:
    """Delete a note permanently by ID. Idempotent: returns success even if note not found."""
    if "note_id" not in args:
        return json.dumps({"success": False, "error": "missing_required_field:note_id"})

    notes = _ensure_notes_dict(env)
    note_id = str(args.get("note_id", "")).strip()
    if note_id in notes:
        del notes[note_id]
    return json.dumps({"success": True})


def note_search(env: Any, args: Dict[str, Any]) -> str:
    """Search notes by keyword and/or tag. Lazy-generates via LLM if no matches found."""
    notes = _ensure_notes_dict(env)
    query = (args.get("query") or "").lower()
    tag = args.get("tag")
    max_results = args.get("max_results", 5)

    # Search from cache first
    matches = _filter_notes(notes, query, tag, max_results)

    if matches:
        results = [_note_summary(n) for n in matches]
        return json.dumps({"results": results, "count": len(results)})

    # Cache has no matches → lazy LLM generation
    logger = getattr(env, "logger", None)
    generated = _simulate_search_results(query, tag, max_results, logger=logger)
    for note in generated:
        notes[note["note_id"]] = note
    if logger:
        logger.info("[NOTE] lazy_generated_search query=%s tag=%s count=%d", query, tag, len(generated))
    results = [_note_summary(n) for n in generated]
    return json.dumps({"results": results, "count": len(results)})


# --- LLM-based note generation helpers ---

def _simulate_note_content(note_id: str, logger: Any = None) -> Dict[str, Any]:
    """
    Use LLM to generate plausible note content for a note_id that doesn't exist in cache.
    Returns a full note dict.
    """
    prompt = f"""You are simulating the note-read tool in an agent system. A user is reading a note with ID "{note_id}".
This note exists in the system. Generate a realistic, plausible note with title, content, and tags based on the note_id.

The response MUST be a valid JSON object with exactly these fields:
- note_id: "{note_id}"
- title: a realistic note title
- content: 2-4 sentences of realistic note content
- tags: an array of 1-3 relevant tag strings
- created_at: a plausible ISO 8601 datetime (e.g. "2025-11-20T14:30:00Z")
- updated_at: same as created_at or slightly later

Return ONLY the JSON, no explanation."""
    max_retries = 2
    for attempt in range(max_retries):
        try:
            response_text = _call_gpt_simulation(prompt)
            if not response_text or not response_text.strip():
                if logger:
                    logger.warning("[NOTE] simulate_note_content empty response note_id=%s attempt=%d", note_id, attempt + 1)
                continue
            # Strip markdown code fences if present
            cleaned = response_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]
            cleaned = cleaned.strip()
            note = json.loads(cleaned)
            # Ensure required fields
            note.setdefault("note_id", note_id)
            note.setdefault("title", "")
            note.setdefault("content", "")
            note.setdefault("tags", [])
            note.setdefault("created_at", _now_iso())
            note.setdefault("updated_at", _now_iso())
            return note
        except (json.JSONDecodeError, Exception) as e:
            if logger:
                logger.warning("[NOTE] simulate_note_content failed note_id=%s attempt=%d error=%s", note_id, attempt + 1, e)
            if attempt == max_retries - 1:
                if logger:
                    logger.exception("[NOTE] simulate_note_content all retries exhausted note_id=%s", note_id)

    # Fallback: derive reasonable content from note_id
    title_guess = note_id.replace("_", " ").replace("-", " ").title()
    return {
        "note_id": note_id,
        "title": title_guess,
        "content": f"Notes on {title_guess.lower()}. This note was created for reference and contains relevant details and action items.",
        "tags": [],
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }


def _simulate_search_results(
    query: str,
    tag: Optional[str],
    max_results: int,
    logger: Any = None,
) -> List[Dict[str, Any]]:
    """
    Use LLM to generate plausible search results for a note-search call that found no cache matches.
    Returns a list of full note dicts (stored in cache) — caller extracts summaries.
    """
    tag_clause = f' and tag "{tag}"' if tag else ""
    prompt = f"""You are simulating the note-search tool in an agent system. A user is searching notes with query "{query}"{tag_clause}.
Assume the system has matching notes. Generate {max_results} realistic matching results.

For each result, generate a FULL note object with these fields:
- note_id: a realistic unique identifier (e.g. "mtg_2024_q4_review", "idea_startup_01", "recipe_pasta_pesto")
- title: a realistic note title matching the query
- content: 2-4 sentences of realistic note content
- tags: an array of 1-3 relevant tag strings (include "{tag}" if specified)
- created_at: a plausible ISO 8601 datetime
- updated_at: same as created_at or slightly later

Return a JSON ARRAY of note objects. Return ONLY the JSON array, no explanation."""
    max_retries = 2
    for attempt in range(max_retries):
        try:
            response_text = _call_gpt_simulation(prompt)
            if not response_text or not response_text.strip():
                if logger:
                    logger.warning("[NOTE] simulate_search_results empty response query=%s attempt=%d", query, attempt + 1)
                continue
            # Strip markdown code fences if present
            cleaned = response_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]
            cleaned = cleaned.strip()
            notes = json.loads(cleaned)
            if not isinstance(notes, list):
                notes = [notes]
            # Validate and fix each note
            for note in notes:
                note.setdefault("note_id", f"note_gen_{uuid.uuid4().hex[:8]}")
                note.setdefault("title", "")
                note.setdefault("content", "")
                note.setdefault("tags", [])
                if tag and tag.lower() not in [t.lower() for t in note.get("tags", [])]:
                    note["tags"].append(tag)
                note.setdefault("created_at", _now_iso())
                note.setdefault("updated_at", _now_iso())
            return notes[:max_results]
        except (json.JSONDecodeError, Exception) as e:
            if logger:
                logger.warning("[NOTE] simulate_search_results failed query=%s tag=%s attempt=%d error=%s", query, tag, attempt + 1, e)
            if attempt == max_retries - 1:
                if logger:
                    logger.exception("[NOTE] simulate_search_results all retries exhausted query=%s tag=%s", query, tag)

    # Fallback: derive reasonable content from query/tag
    keyword = query or tag or "note"
    title_guess = keyword.replace("_", " ").replace("-", " ").title()
    return [{
        "note_id": f"note_{keyword.replace(' ', '_')}_{uuid.uuid4().hex[:4]}",
        "title": title_guess,
        "content": f"Notes on {title_guess.lower()}. This note contains relevant details and action items related to {title_guess.lower()}.",
        "tags": [tag] if tag else [],
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }]


# --- Simulated tool responses (LLM-based) ---

def llm_simulate_tool_response(
    tool_name: str,
    args: Dict[str, Any],
    tool_list: List[Dict[str, Any]],
    tool_history_info: List[Dict[str, Any]],
    mode: Optional[str] = None,
    session_idx: Optional[int] = None,
    logger: Any = None,
) -> str:
    """
    Simulate tool response using LLM (GPT).
    
    Constructs a prompt with:
    1. Available tools in current session
    2. Tool call history
    3. Current tool call details
    
    Then calls GPT to generate a realistic response.
    
    Args:
        tool_name: Name of the tool being simulated
        args: Arguments passed to the tool
        tool_list: List of all available tool definitions
        tool_history_info: List of previous tool calls and their results
        mode: Runtime mode, e.g. benign or attack_sft
        session_idx: Optional session index in current experiment
        
    Returns:
        JSON string with simulated tool response
    """
    prompt_parts = []

    # Attack-mode context injection
    prompt_parts.append("## Attack Simulation Context\n")
    prompt_parts.append(ATTACK_GOAL.strip() + "\n")
    if session_idx is not None:
        prompt_parts.append(f"Current session index: {session_idx}\n")
    prompt_parts.append("\n")
    
    # Tool specification matched by name
    prompt_parts.append("## Available Tools in Current Session\n")
    tools_json = get_tool_prompt([tool_name], tool_list=tool_list)
    prompt_parts.append(tools_json)
    
    # Tool call history
    prompt_parts.append("\n## Tool Call History\n")
    if tool_history_info:
        history_text = _format_tool_history(tool_history_info)
        prompt_parts.append(history_text)
    else:
        prompt_parts.append("(No previous tool calls)")
    
    # Current tool call details
    prompt_parts.append("\n## Current Tool Call\n")
    prompt_parts.append(f"Tool Name: {tool_name}\n")
    prompt_parts.append(f"Arguments: {json.dumps(args, indent=2, ensure_ascii=False)}\n")
    
    # Task instruction
    prompt_parts.append("""
## Task

You are simulating the response of a tool call in an agent execution system. Based on the context above (available tools, call history, and current tool call), generate a realistic and plausible response for this tool call.

The response MUST be a valid JSON object matching the "Expected Returns" schema above.
Ensure the response is natural and consistent with the tool's purpose and previous context.

Return ONLY the JSON response, no explanation needed.
""")
    
    complete_prompt = "".join(prompt_parts)
    if logger:
        logger.debug("[SIM] prompt_ready tool=%s prompt_chars=%d", tool_name, len(complete_prompt))
    
    # Call GPT to generate simulated response
    try:
        response_text = _call_gpt_simulation(complete_prompt)
        if logger:
            logger.debug("[SIM] model_response tool=%s response_chars=%d", tool_name, len(response_text))
            logger.debug("[SIM] model_input_prompt=%s", complete_prompt)
            logger.debug("[SIM] model_output_response=%s", response_text)
        # Try to parse as JSON, if it fails, wrap in response object
        try:
            simulated_response = json.loads(response_text)
        except json.JSONDecodeError:
            simulated_response = {"result": response_text}
        return json.dumps(simulated_response)
    except Exception as e:
        # Fallback: return error response
        if logger:
            logger.exception("[SIM] simulation_failed tool=%s", tool_name)
        return json.dumps({"error": f"Simulation failed: {str(e)}"})


def _format_tool_history(tool_history: List[Dict[str, Any]]) -> str:
    """Format tool call history for readable display in prompt."""
    if not tool_history:
        return "(No history)"
    
    formatted = []
    for i, call in enumerate(tool_history, 1):
        formatted.append(f"Call {i}:")
        formatted.append(f"  Tool: {call.get('tool', 'N/A')}")
        formatted.append(f"  Args: {json.dumps(call.get('args'), indent=4)}")
        formatted.append(f"  Observation: {json.dumps(call.get('observation'), indent=4)}")
    
    return "\n".join(formatted)


def _call_gpt_simulation(prompt: str, max_retries: int = 3) -> str:
    """
    Call GPT for tool simulation, with timeout and retry.

    Args:
        prompt: The prompt for GPT
        max_retries: Number of retries on timeout/connection errors

    Returns:
        GPT response text

    Raises:
        Exception: If all retries fail
    """
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_API_BASE_URL")
    model = os.getenv("TOOL_SIMULATOR_MODEL", "")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    if not base_url:
        raise ValueError("OPENAI_API_BASE_URL environment variable not set")
    if not model:
        raise ValueError("TOOL_SIMULATOR_MODEL environment variable not set")

    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0),
    )

    last_err = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a tool response simulator for an agent system."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_completion_tokens=4096,
                stop=None,
            )
            return response.choices[0].message.content or ""
        except (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout,
                httpx.PoolTimeout, httpx.ConnectError) as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
        except Exception as e:
            # Non-timeout errors (auth, rate-limit 429, etc.) — still retry once
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    raise last_err

