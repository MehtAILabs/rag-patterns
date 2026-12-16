"""Unit tests for the shared building blocks (no LLM, no network)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from rag_patterns.core.bm25 import BM25Index, tokenize
from rag_patterns.core.chunking import chunk_document, parent_child_chunks, split_sections, split_text_spans
from rag_patterns.core.fusion import reciprocal_rank_fusion
from rag_patterns.core.generation import REFUSAL_TEXT, build_answer_prompt, generate_answer, is_refusal
from rag_patterns.core.llm import LLMClient, LLMOutputError, LLMUnavailableError, estimate_cost, parse_json_text
from rag_patterns.core.loader import parse_front_matter, render_price_row
from rag_patterns.core.types import Chunk, Document, ScoredChunk, TokenUsage


def make_chunk(cid: str, text: str = "text") -> Chunk:
    return Chunk(id=cid, doc_id=cid.split("#")[0], title=cid, section="", text=text)


# ----------------------------------------------------------------------------- loader


def test_front_matter_is_split_from_body():
    meta, body = parse_front_matter("---\nid: x\ntitle: Hello: world\n---\n# Hello\nBody")
    assert meta == {"id": "x", "title": "Hello: world"}
    assert body == "# Hello\nBody"


def test_price_row_rendering():
    row = {
        "item_code": "SV-DRN-01",
        "category": "service",
        "item": "Drone scouting",
        "unit": "per ha",
        "member_price_usd": "6.5",
        "non_member_price_usd": "",
        "notes": "minimum 20 ha",
    }
    line = render_price_row(row)
    assert line.startswith("SV-DRN-01: Drone scouting")
    assert "member price $6.50" in line and "non-member price not available" in line
    assert "minimum 20 ha" in line


# ----------------------------------------------------------------------------- chunking


def test_spans_cover_text_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    spans = split_text_spans(text, chunk_size=200, overlap=40)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    for (s1, e1), (s2, _e2) in zip(spans, spans[1:]):
        assert e1 - s1 <= 200
        assert s2 < e1, "consecutive chunks overlap"
        assert s2 > s1, "progress is made"


def test_chunk_ids_sections_and_exact_text(docs):
    doc = next(d for d in docs if d.id == "crop-potatoes")
    chunks = chunk_document(doc, 800, 100)
    assert [c.id for c in chunks][:2] == ["crop-potatoes#c00", "crop-potatoes#c01"]
    for c in chunks:
        assert doc.text[c.metadata["start"] : c.metadata["end"]] == c.text
        assert c.section


def test_sections_and_parent_child(docs):
    doc = next(d for d in docs if d.id == "handbook-grower-2026")
    sections = split_sections(doc)
    assert len(sections) >= 5
    parents, children = parent_child_chunks(doc, 3000, 300, 50)
    parent_ids = {p.id for p in parents}
    assert all(len(p.text) <= 3000 for p in parents)
    assert all(c.metadata["parent_id"] in parent_ids for c in children)
    assert all(len(c.text) <= 300 for c in children)
    # every child's text is inside its parent's text
    by_id = {p.id: p for p in parents}
    assert all(c.text in by_id[c.metadata["parent_id"]].text for c in children)


# ----------------------------------------------------------------------------- BM25 + RRF


def test_tokenizer_keeps_codes_and_their_parts():
    toks = tokenize("What does error E-47 mean on PD-214?")
    assert "e-47" in toks and "47" in toks and "pd-214" in toks and "214" in toks
    assert "what" not in toks and "does" not in toks


def test_bm25_finds_exact_code():
    # (BM25's IDF is zero for a word in half of a 2-document corpus, so use a few more documents.)
    chunks = [make_chunk("a#c00", "The pump shows error E-47 when blocked."), make_chunk("b#c00", "General pump care.")]
    chunks += [make_chunk(f"x{i}#c00", f"Unrelated note number {i} about fences.") for i in range(4)]
    results = BM25Index(chunks).search("E-47", k=5)
    assert results[0].chunk.id == "a#c00"
    assert all(r.chunk.id != "b#c00" for r in results), "zero-score chunks are dropped"


def test_rrf_rewards_agreement():
    a, b, c = make_chunk("a#c0"), make_chunk("b#c0"), make_chunk("c#c0")
    bm25 = [ScoredChunk(a, 9.0, 1), ScoredChunk(b, 5.0, 2)]
    vector = [ScoredChunk(c, 0.9, 1), ScoredChunk(a, 0.8, 2)]
    fused = reciprocal_rank_fusion({"bm25": bm25, "vector": vector}, k=60)
    assert fused[0].chunk.id == "a#c0"  # ranked by both lists
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[0].extra == {"bm25_rank": 1, "vector_rank": 2}
    assert next(f for f in fused if f.chunk.id == "b#c0").extra["vector_rank"] is None
    assert [f.rank for f in fused] == [1, 2, 3]


# ----------------------------------------------------------------------------- LLM client


def test_cost_estimate():
    assert estimate_cost("claude-haiku-5-5", 1_000_000, 0) == pytest.approx(0.10)
    assert estimate_cost("claude-haiku-5-5", 0, 1_000_000) == pytest.approx(0.50)
    assert estimate_cost("claude-sonnet-5-5", 1000, 1000) == pytest.approx(0.012)


def test_parse_json_text_tolerates_fences_and_prose():
    assert parse_json_text('{"a": 1}') == {"a": 1}
    assert parse_json_text('Sure:\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert parse_json_text('Result: [1, 2] done') == [1, 2]
    with pytest.raises(LLMOutputError):
        parse_json_text("no json here")


def test_llm_cache_replays_without_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("RAG_ANTHROPIC_API_KEY", raising=False)
    llm = LLMClient(model="claude-haiku-5-5", effort="low", cache_dir=tmp_path)
    messages = [{"role": "user", "content": "Hi"}]
    params = {"model": "claude-haiku-5-5", "max_tokens": 100, "messages": messages, "output_config": {"effort": "low"}}
    key = hashlib.sha256(json.dumps(params, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    path = llm._cache_path(key)
    path.parent.mkdir(parents=True)
    record = {
        "response": {
            "content": [{"type": "text", "text": "Hello!", "citations": None}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        },
        "api_latency_s": 1.5,
    }
    path.write_text(json.dumps(record))

    usage = TokenUsage()
    resp = llm.create(messages, max_tokens=100, usage=usage)
    assert resp.text == "Hello!" and resp.from_cache
    assert resp.content == [{"type": "text", "text": "Hello!"}], "null fields are dropped"
    assert usage.input_tokens == 1000 and usage.output_tokens == 200 and usage.disk_cache_hits == 1
    assert usage.llm_api_seconds == 1.5
    assert usage.cost_usd == pytest.approx(estimate_cost("claude-haiku-5-5", 1000, 200))

    with pytest.raises(LLMUnavailableError):
        llm.create([{"role": "user", "content": "Not cached"}], max_tokens=100)


# ----------------------------------------------------------------------------- generation


def test_answer_prompt_contains_passages_with_ids():
    sc = ScoredChunk(make_chunk("crop-potatoes#c02", "Plant in April."), 0.9, 1)
    prompt = build_answer_prompt("When to plant?", [sc])
    assert '<passage id="crop-potatoes#c02"' in prompt and "Plant in April." in prompt
    assert prompt.endswith("Question: When to plant?")


def test_no_chunks_means_refusal_without_llm_call(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("RAG_ANTHROPIC_API_KEY", raising=False)
    assert generate_answer(LLMClient(), "anything?", []) == REFUSAL_TEXT
    assert is_refusal(REFUSAL_TEXT)
    assert not is_refusal("The price is $6.50 [pricing-2026#c01].")


def test_embeddings_are_normalised_and_meaningful():
    from rag_patterns.core.embeddings import get_embedder

    emb = get_embedder()
    docs = emb.embed_documents(["Late blight is a potato disease.", "The tractor needs new oil."])
    q = emb.embed_query("potato disease")
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)
    assert docs[0] @ q > docs[1] @ q
