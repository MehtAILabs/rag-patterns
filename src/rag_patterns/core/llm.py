"""The Anthropic LLM client used by every technique.

Three things on top of the plain SDK call:

1. **An on-disk response cache.** The cache key is a SHA-256 hash of the full request
   (model, system prompt, messages, tools, output format). Re-running the eval or the app
   with the same inputs costs nothing and needs no network. Delete `.cache/llm/` to start fresh.
2. **Token and cost accounting.** Every call adds its token counts and an estimated cost to
   a `TokenUsage` object, so each `RAGResult` reports what the query cost.
3. **Honest latency.** On a cache hit we still record how long the API took when the call
   was really made, so cached re-runs report realistic latencies.

If `ANTHROPIC_API_KEY` is not set, cached responses are still served; any call that is not
in the cache raises `LLMUnavailableError`, which pipelines turn into a clear message.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_patterns.config import get_api_key, get_settings
from rag_patterns.core.types import TokenUsage

# US$ per million tokens (input, output), for prompts up to 100K tokens.
# Source: Anthropic price list as of late 2026. Cache reads cost 0.1x input, 5-minute cache writes 1.25x.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
}
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25


class LLMUnavailableError(RuntimeError):
    """Raised when a call is needed but no API key is configured (and it is not cached)."""


class LLMOutputError(RuntimeError):
    """Raised when the model refused or returned output we cannot parse."""


def estimate_cost(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    price_in, price_out = PRICES_PER_MTOK.get(model, PRICES_PER_MTOK["claude-haiku-5-5"])
    return (
        input_tokens * price_in
        + cache_read * price_in * CACHE_READ_MULTIPLIER
        + cache_write * price_in * CACHE_WRITE_MULTIPLIER
        + output_tokens * price_out
    ) / 1_000_000


def parse_json_text(text: str) -> Any:
    """Parse JSON from model output, tolerating surrounding prose or code fences."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMOutputError(f"Could not parse JSON from model output: {text[:200]!r}")


def clean_content_block(block: dict[str, Any]) -> dict[str, Any]:
    """Drop null fields from a response content block so it can be sent back in `messages`."""
    return {k: v for k, v in block.items() if v is not None}


@dataclass
class LLMResponse:
    text: str  # all text blocks joined
    content: list[dict[str, Any]]  # raw content blocks (text, thinking, tool_use, ...)
    stop_reason: str | None
    usage: TokenUsage
    from_cache: bool
    request: dict[str, Any] = field(default_factory=dict)

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]


class LLMClient:
    def __init__(self, model: str | None = None, effort: str | None = None, cache_dir: Path | None = None):
        settings = get_settings()
        self.model = model or settings.llm_model
        self.effort = effort or settings.llm_effort
        self.base_url = settings.llm_base_url
        self.cache_dir = (cache_dir or settings.cache_dir) / "llm"
        self.use_cache = os.environ.get("RAG_LLM_CACHE", "1") != "0"
        self._client = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return get_api_key() is not None

    def _sdk(self):
        with self._lock:
            if self._client is None:
                import anthropic

                self._client = anthropic.Anthropic(
                    api_key=get_api_key(), base_url=self.base_url, max_retries=4
                )
        return self._client

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / self.model / key[:2] / f"{key}.json"

    def create(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        effort: str | None = None,
        usage: TokenUsage | None = None,
    ) -> LLMResponse:
        """Send one Messages API request (or replay it from the disk cache)."""
        output_config: dict[str, Any] = {"effort": effort or self.effort}
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "output_config": output_config,
        }
        if system:
            params["system"] = system
        if tools:
            params["tools"] = tools

        key = hashlib.sha256(json.dumps(params, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = self._cache_path(key)
        started = time.perf_counter()
        if self.use_cache and path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            from_cache = True
        else:
            if not self.available:
                raise LLMUnavailableError(
                    "ANTHROPIC_API_KEY is not set, so this LLM step cannot run "
                    "(and its response is not in the local cache)."
                )
            t0 = time.perf_counter()
            response = self._sdk().messages.create(**params)
            record = {"response": response.to_dict(), "api_latency_s": time.perf_counter() - t0, "created": time.time()}
            if self.use_cache:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
                    json.dump(record, tmp)
                os.replace(tmp.name, path)
            from_cache = False
        wall = time.perf_counter() - started

        resp = record["response"]
        u = resp.get("usage") or {}
        call_usage = TokenUsage(
            input_tokens=int(u.get("input_tokens") or 0),
            output_tokens=int(u.get("output_tokens") or 0),
            cache_read_tokens=int(u.get("cache_read_input_tokens") or 0),
            cache_write_tokens=int(u.get("cache_creation_input_tokens") or 0),
            llm_calls=1,
            disk_cache_hits=1 if from_cache else 0,
            llm_api_seconds=float(record.get("api_latency_s", 0.0)),
            llm_wall_seconds=wall,
        )
        call_usage.cost_usd = estimate_cost(
            self.model,
            call_usage.input_tokens,
            call_usage.output_tokens,
            call_usage.cache_read_tokens,
            call_usage.cache_write_tokens,
        )
        if usage is not None:
            usage.add(call_usage)

        content = [clean_content_block(b) for b in resp.get("content", [])]
        text = "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
        return LLMResponse(
            text=text,
            content=content,
            stop_reason=resp.get("stop_reason"),
            usage=call_usage,
            from_cache=from_cache,
            request=params,
        )

    def complete(self, prompt: str | list[dict[str, Any]], *, system: str | None = None, **kwargs) -> LLMResponse:
        """One user turn in, one answer out."""
        return self.create([{"role": "user", "content": prompt}], system=system, **kwargs)

    def complete_json(self, prompt: str | list[dict[str, Any]], schema: dict[str, Any], *, system: str | None = None, **kwargs) -> tuple[Any, LLMResponse]:
        """Ask for JSON that matches `schema` (structured outputs) and parse it."""
        response = self.complete(prompt, system=system, json_schema=schema, **kwargs)
        if response.stop_reason == "refusal":
            raise LLMOutputError("The model declined this request (stop_reason=refusal).")
        return parse_json_text(response.text), response
