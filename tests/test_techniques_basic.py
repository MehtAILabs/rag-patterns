"""Techniques 1–3 (naive, hybrid, rerank): real retrieval on the real corpus, no LLM needed.

The retrieval assertions below use the real embedding and cross-encoder models. The live
tests at the bottom also generate answers with the Anthropic API.
"""

from __future__ import annotations

import pytest
from conftest import requires_llm

from rag_patterns.core.generation import REFUSAL_PREFIX
from rag_patterns.core.types import RAGPipeline
from rag_patterns.techniques import TECHNIQUES
from rag_patterns.techniques.base import QueryContext

BASIC = ["naive", "hybrid", "rerank"]


def retrieve(pipeline, question):
    ctx = QueryContext()
    chunks = pipeline.retrieve(question, ctx)
    return chunks, ctx


@pytest.mark.parametrize("key", BASIC)
def test_pipeline_interface_and_trace(indexed, key):
    p = indexed(key)
    assert isinstance(p, RAGPipeline)
    chunks, ctx = retrieve(p, "How deep should GF Amberline winter wheat be drilled?")
    assert len(chunks) == p.top_k == 5
    assert [c.rank for c in chunks] == [1, 2, 3, 4, 5]
    assert all(c.chunk.doc_id == "crop-winter-wheat" for c in chunks[:3])
    assert len(ctx.trace) >= 2 and all(step.name and step.description for step in ctx.trace)


@pytest.mark.parametrize("key", BASIC)
def test_query_without_llm_still_returns_chunks(indexed, key, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("RAG_ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("RAG_LLM_CACHE", "0")
    p = TECHNIQUES[key]()  # fresh client picks up RAG_LLM_CACHE=0
    p.__dict__.update({k: v for k, v in indexed(key).__dict__.items() if k != "llm"})
    result = p.query("What is the re-entry interval after a field has been sprayed with mancozeb?")
    assert result.answer is None and result.error.startswith("LLM unavailable")
    assert len(result.chunks) == 5 and result.latency_s > 0


def test_naive_scores_are_cosine_similarities_in_order(indexed):
    chunks, _ = retrieve(indexed("naive"), "Which zone draws water through gate S2?")
    scores = [c.score for c in chunks]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)


def test_hybrid_finds_exact_code_steps_that_vector_search_misses(indexed):
    q = "What should an operator do when the HT-450 shows code F-12?"
    naive_ids = [c.chunk.id for c in retrieve(indexed("naive"), q)[0]]
    hybrid, ctx = retrieve(indexed("hybrid"), q)
    hybrid_ids = [c.chunk.id for c in hybrid]
    procedure = {f"equipment-harrowfield-ht450-tractor#c0{i}" for i in (5, 6, 7)}
    assert procedure <= set(hybrid_ids)
    assert not procedure <= set(naive_ids)
    assert all({"bm25_rank", "vector_rank"} <= set(c.extra) for c in hybrid)
    assert any(step.kind == "comparison" for step in ctx.trace)


def test_hybrid_fusion_can_lose_the_best_vector_results(indexed):
    """Documented limitation (see the demo): weak matches in both lists beat strong matches in one."""
    q = "Can young farmers get a discount?"
    naive_docs = {c.chunk.doc_id for c in retrieve(indexed("naive"), q)[0]}
    hybrid_docs = {c.chunk.doc_id for c in retrieve(indexed("hybrid"), q)[0]}
    assert "policy-membership" in naive_docs
    assert "policy-membership" not in hybrid_docs


def test_rerank_moves_the_answer_chunk_up(indexed):
    q = "What is the re-entry interval after a field has been sprayed with mancozeb?"
    naive_ids = [c.chunk.id for c in retrieve(indexed("naive"), q)[0]]
    reranked, ctx = retrieve(indexed("rerank"), q)
    assert reranked[0].chunk.id == "policy-chemical-safety#c05"
    assert naive_ids.index("policy-chemical-safety#c05") > 0
    assert reranked[0].extra["before_rank"] > 1
    candidates = next(s for s in ctx.trace if s.kind == "ranking")
    assert len(candidates.data) == 20


def test_rerank_can_push_out_the_answer_chunk(indexed):
    """Documented limitation (see the demo): the general-purpose cross-encoder drops the F-12 steps."""
    q = "What should an operator do when the HT-450 shows code F-12?"
    steps = "equipment-harrowfield-ht450-tractor#c06"
    naive_ids = [c.chunk.id for c in retrieve(indexed("naive"), q)[0]]
    reranked = retrieve(indexed("rerank"), q)[0]
    assert steps in naive_ids
    assert steps not in [c.chunk.id for c in reranked]
    assert reranked[0].chunk.doc_id == "policy-equipment-booking"


def test_naive_demo_claims(indexed):
    wheat = retrieve(indexed("naive"), "How deep should GF Amberline winter wheat be drilled?")[0]
    assert {c.chunk.doc_id for c in wheat} == {"crop-winter-wheat"}
    assert any(c.chunk.section.startswith("Drilling") for c in wheat)
    pivot = retrieve(indexed("naive"), "Who should I call if a pivot irrigating Zone A stops with ALARM 3?")[0]
    assert {c.chunk.doc_id for c in pivot} == {"equipment-rainline-cp3-pivot"}
    assert not any("Report it to the Equipment & Workshop Manager" in c.chunk.text for c in pivot)


# ----------------------------------------------------------------------------- live (needs API key)


@requires_llm
@pytest.mark.llm
@pytest.mark.parametrize("key", BASIC)
def test_live_answer_end_to_end(indexed, key):
    result = indexed(key).query("What is the re-entry interval after a field has been sprayed with mancozeb?")
    assert result.error is None, result.error
    assert "24" in result.answer
    assert "[" in result.answer, "the answer cites chunk ids"
    assert result.usage.llm_calls >= 1 and result.usage.cost_usd > 0


@requires_llm
@pytest.mark.llm
@pytest.mark.parametrize("key", BASIC)
def test_live_refuses_unanswerable(indexed, key):
    result = indexed(key).query("Does GreenFields Co-op offer crop insurance to its members?")
    assert result.error is None, result.error
    assert REFUSAL_PREFIX.lower() in result.answer.lower()
