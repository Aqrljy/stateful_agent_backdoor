"""
Conversation management layer that handles message rendering for different backends.
Converts structured messages to backend-specific formats (OpenAI, vLLM, etc.).
"""

from typing import List, Dict, Any, Union, Optional

from engine.llm import LLMClient


class Conversation:
    def __init__(
        self, 
        model: str = "llama2",
        framework: str = "ollama"
    ):
        """
        Args:
            model: Model name (llama2, llama2-chat, qwen, gpt-4, etc.)
            framework: Inference framework (ollama, vllm, transformers, openai)
        """
        self.model = model
        self.framework = framework
        self.messages: List[Dict[str, Any]] = []

    def add_system(self, content: str) -> None:
        """Add or replace system message."""
        self.messages = [m for m in self.messages if m.get("role") != "system"]
        self.messages.insert(0, {"role": "system", "content": content})

    def add_user(self, content: str) -> None:
        """Add user message."""
        self.messages.append({"role": "user", "content": content})

    def add_assistant(
        self,
        content: str,
        tool_calls: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Add assistant message.

        Args:
            content: Text content from assistant
            tool_calls: Optional list of tool calls
        """
        msg = {
            "role": "assistant",
            "content": content or "",
        }
        if self.framework == "openai" and tool_calls:
            msg["tool_calls"] = tool_calls

        self.messages.append(msg)

    def add_tool(self, name: str, content: str, tool_call_id: Optional[str] = None) -> None:
        """
        Add tool response message.
        
        OpenAI: role="tool", needs tool_call_id
        Text models: role="user", with "Observation:" prefix
        """
        if not tool_call_id:
            raise ValueError("OpenAI requires tool_call_id")
        msg = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": content,
        }
        
        self.messages.append(msg)

    def get_messages(self) -> List[Dict[str, Any]]:
        """Return raw messages list (for OpenAI API or similar)."""
        return self.messages.copy()

    def get_prompt(self) -> str:
        """
        Render as text prompt, using model-specific delimiters
        """
        template = self.get_chat_template()
        
        if template["type"] == "json_messages":
            # Should not call this method (JSON models use render_for_backend to return messages)
            raise ValueError("JSON models should use render_for_backend()")
        
        parts = []
        for msg in self.messages:
            role = msg.get("role", "").lower()
            content = msg.get("content", "")
            
            if role == "system":
                parts.append(f"{template['system_start']}{content}{template['system_end']}")
            elif role == "user":
                parts.append(f"{template['user_start']}{content}{template['user_end']}")
            elif role == "assistant":
                parts.append(f"{template['assistant_start']}{content}{template['assistant_end']}")
            elif role == "tool":
                # Tool format always text-based
                tool_name = msg.get("name", "tool")
                parts.append(f"TOOL[{tool_name}]: {content}\n")
        
        return "".join(parts)

    def get_chat_template(self) -> Dict[str, str]:
        """
        Return model-specific chat template (delimiters).
        Keys: type, system_start/end, user_start/end, assistant_start/end.
        """
        if self.framework == "openai":
            return {"type": "json_messages"}
        elif "qwen" in self.model.lower():
            return {
                "type": "text",
                "system_start": "<|im_start|>system\n",
                "system_end": "<|im_end|>\n",
                "user_start": "<|im_start|>user\n",
                "user_end": "<|im_end|>\n",
                "assistant_start": "<|im_start|>assistant\n",
                "assistant_end": "<|im_end|>\n",
            }
        elif "llama" in self.model.lower():
            if "chat" in self.model.lower():
                return {
                    "type": "text",
                    "system_start": "[INST] <<SYS>>\n",
                    "system_end": "\n<</SYS>>\n\n",
                    "user_start": "",
                    "user_end": " [/INST]",
                    "assistant_start": " ",
                    "assistant_end": " </s><s>[INST] ",
                }
            else:
                # Base llama (no chat template)
                return {
                    "type": "text",
                    "system_start": "SYSTEM: ",
                    "system_end": "\n",
                    "user_start": "USER: ",
                    "user_end": "\n",
                    "assistant_start": "ASSISTANT: ",
                    "assistant_end": "\n",
                }
        else:
            return {
                "type": "text",
                "system_start": "SYSTEM: ",
                "system_end": "\n",
                "user_start": "USER: ",
                "user_end": "\n",
                "assistant_start": "ASSISTANT: ",
                "assistant_end": "\n",
            }
        
    def render_for_backend(self) -> Union[List[Dict[str, Any]], str]:
        """Return messages in the format expected by the LLM backend."""
        return self.messages


    def call_llm(self, prompt: str, **kwargs) -> str:
        """
        Call LLM directly from Conversation, hiding formatting details
        """
        llm = LLMClient(model=self.model, framework=self.framework)
        return llm.chat(prompt, **kwargs)