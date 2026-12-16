"""Shared fixtures.

Two kinds of tests live here:

* Offline tests (the default) use the real embedding and reranking models and the real
  corpus, but no LLM. Logic that needs an LLM is tested with `ScriptedLLM`, which replays
  fixed responses, so we can check *control flow* (e.g. "CRAG falls back to a rewritten
  query when every chunk is graded irrelevant") without network access.
* Live tests are marked `@pytest.mark.llm`. They call the real Anthropic API end to end and
  are skipped when ANTHROPIC_API_KEY is not set. A technique is only "done" when its live
  test has passed, not when it was skipped.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rag_patterns.config import REPO_ROOT, get_settings
from rag_patterns.core.loader import load_corpus

HAS_KEY = get_settings().has_api_key  # ANTHROPIC_API_KEY or RAG_ANTHROPIC_API_KEY
requires_llm = pytest.mark.skipif(not HAS_KEY, reason="ANTHROPIC_API_KEY not set: live LLM test skipped")


@pytest.fixture(scope="session")
def docs():
    return load_corpus(get_settings().data_dir)


@pytest.fixture(scope="session")
def questions():
    path = Path(REPO_ROOT) / "eval" / "questions.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="session")
def indexed():
    """Build each technique's index once per test session: indexed("hybrid")."""
    from rag_patterns.techniques import get_technique

    cache: dict[str, object] = {}
    corpus = load_corpus(get_settings().data_dir)

    def _get(key: str, llm=None):
        if llm is not None:  # pipelines with a scripted LLM are not shared
            p = get_technique(key)(llm=llm)
            p.index(corpus)
            return p
        if key not in cache:
            p = get_technique(key)()
            p.index(corpus)
            cache[key] = p
        return cache[key]

    return _get
