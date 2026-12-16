"""Test helpers: a scripted stand-in for the LLM client.

`ScriptedLLM` answers each call with the next item from a list, or by calling a function
with the request. It exists to test the *control flow* of LLM-driven techniques offline.
It is never used to claim a technique works end to end: that is what the live tests are for.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from rag_patterns.core.llm import LLMClient, LLMResponse
from rag_patterns.core.types import TokenUsage


def text_response(text: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "stop_reason": stop_reason}


def json_response(data: Any) -> dict[str, Any]:
    return text_response(json.dumps(data))


def tool_response(name: str, tool_input: dict[str, Any], tool_id: str = "toolu_1", text: str = "") -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    content.append({"type": "tool_use", "id": tool_id, "name": name, "input": tool_input})
    return {"content": content, "stop_reason": "tool_use"}


class ScriptedLLM(LLMClient):
    """Returns scripted responses instead of calling the API.

    `script` is either a list of response dicts (consumed in order) or a function
    `(request_params) -> response dict` for order-independent calls (e.g. threads).
    """

    def __init__(self, script: list[dict[str, Any]] | Callable[[dict[str, Any]], dict[str, Any]]):
        super().__init__(model="claude-haiku-5-5", effort="low")
        self.script = script
        self.requests: list[dict[str, Any]] = []

    @property
    def available(self) -> bool:
        return True

    def create(self, messages, *, system=None, max_tokens=4096, tools=None, json_schema=None, effort=None, usage=None) -> LLMResponse:
        params = {"messages": messages, "system": system, "tools": tools, "json_schema": json_schema}
        self.requests.append(params)
        if callable(self.script):
            resp = self.script(params)
        else:
            if not self.script:
                raise AssertionError("ScriptedLLM ran out of scripted responses")
            resp = self.script.pop(0)
        call_usage = TokenUsage(input_tokens=100, output_tokens=20, llm_calls=1)
        if usage is not None:
            usage.add(call_usage)
        content = resp["content"]
        text = "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
        return LLMResponse(text=text, content=content, stop_reason=resp.get("stop_reason"), usage=call_usage, from_cache=False, request=params)


def last_user_text(params: dict[str, Any]) -> str:
    """The text of the last user message in a request (string or content blocks)."""
    content = params["messages"][-1]["content"]
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") or json.dumps(b.get("content", "")) for b in content if isinstance(b, dict))
