"""Shared plumbing for every technique: the query loop, the trace and the CLI.

A technique subclasses `BasePipeline` and implements two methods:

    _build_index(docs)          - chunk, embed and store the documents
    retrieve(question, ctx)     - return the chunks to answer from, adding trace steps to ctx

Techniques that interleave retrieval and generation (corrective RAG, self-RAG, the agent)
override `run(question, ctx)` instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from typing import ClassVar

import numpy as np

from rag_patterns.config import get_settings
from rag_patterns.core.chunking import chunk_corpus
from rag_patterns.core.embeddings import get_embedder
from rag_patterns.core.generation import build_answer_prompt, generate_answer
from rag_patterns.core.llm import LLMClient, LLMOutputError, LLMUnavailableError
from rag_patterns.core.loader import load_corpus
from rag_patterns.core.types import Chunk, Document, RAGResult, ScoredChunk, TokenUsage, TraceStep
from rag_patterns.core.vectorstore import VectorStore

# Naive chunking settings shared by most techniques, so their results are comparable.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


class QueryContext:
    """Collects the trace and token usage while one question is being answered."""

    def __init__(self) -> None:
        self.trace: list[TraceStep] = []
        self.usage = TokenUsage()
        self.final_chunks: list[ScoredChunk] = []

    def step(self, name: str, description: str, kind: str = "text", data=None) -> None:
        self.trace.append(TraceStep(name=name, description=description, kind=kind, data=data))


def rows(chunks: list[ScoredChunk], limit: int | None = None) -> list[dict]:
    return [c.as_row() for c in (chunks[:limit] if limit else chunks)]


def compact_rows(chunks: list[ScoredChunk], limit: int | None = None) -> list[dict]:
    """Rank, chunk id and score only: for showing several rankings side by side."""
    return [{"rank": c.rank, "chunk": c.chunk.id, "score": round(float(c.score), 4)} for c in (chunks[:limit] if limit else chunks)]


def rerank_positions(chunks: list[ScoredChunk], source: str | None = None) -> list[ScoredChunk]:
    """Return copies of `chunks` with ranks 1..n (and optionally a new source label)."""
    return [
        ScoredChunk(chunk=c.chunk, score=c.score, rank=i, source=source or c.source, extra=dict(c.extra))
        for i, c in enumerate(chunks, start=1)
    ]


def describe_vector(vec: np.ndarray) -> str:
    head = ", ".join(f"{x:+.3f}" for x in vec[:6])
    return f"A {len(vec)}-dimensional unit vector: [{head}, …]"


class BasePipeline:
    key: ClassVar[str] = ""
    number: ClassVar[int] = 0
    title: ClassVar[str] = ""
    summary: ClassVar[str] = ""
    needs_llm_to_index: ClassVar[bool] = False
    needs_llm_to_retrieve: ClassVar[bool] = False
    # A demo without generated answers is still useful only if retrieval alone shows the idea.
    demo_needs_llm: ClassVar[bool] = False

    def __init__(self, top_k: int | None = None, llm: LLMClient | None = None):
        self.top_k = top_k or get_settings().top_k
        self.llm = llm or LLMClient()
        self.embedder = get_embedder()
        self.index_usage = TokenUsage()  # LLM cost of building the index (contextual, graph)
        self.index_seconds = 0.0
        self.docs: list[Document] = []
        self.indexed = False

    @property
    def name(self) -> str:
        return self.key

    # ----- indexing -------------------------------------------------------------
    def index(self, docs: list[Document]) -> None:
        start = time.perf_counter()
        self.docs = docs
        self._build_index(docs)
        self.index_seconds = time.perf_counter() - start
        self.indexed = True

    def _build_index(self, docs: list[Document]) -> None:
        raise NotImplementedError

    def build_vector_store(self, chunks: list[Chunk], table: str | None = None, texts: list[str] | None = None) -> VectorStore:
        """Embed chunks (or the given texts, one per chunk) into a LanceDB table."""
        vectors = self.embedder.embed_documents(texts if texts is not None else [c.text for c in chunks])
        store = VectorStore(table or self.key)
        store.add(chunks, vectors)
        return store

    def naive_chunks(self, docs: list[Document]) -> list[Chunk]:
        return chunk_corpus(docs, CHUNK_SIZE, CHUNK_OVERLAP)

    # ----- querying -------------------------------------------------------------
    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        raise NotImplementedError

    def generate(self, question: str, chunks: list[ScoredChunk], ctx: QueryContext) -> str:
        ctx.step(
            "Prompt sent to the LLM",
            f"The question and the {len(chunks)} retrieved chunks go to {self.llm.model}. "
            "The model must answer only from these passages and cite them by id.",
            kind="prompt",
            data=build_answer_prompt(question, chunks),
        )
        return generate_answer(self.llm, question, chunks, ctx.usage)

    def run(self, question: str, ctx: QueryContext) -> str:
        chunks = self.retrieve(question, ctx)
        ctx.final_chunks = chunks
        return self.generate(question, chunks, ctx)

    def query(self, question: str) -> RAGResult:
        if not self.indexed:
            raise RuntimeError(f"{self.title}: call index(docs) before query()")
        ctx = QueryContext()
        start = time.perf_counter()
        answer, error = None, None
        try:
            answer = self.run(question, ctx)
        except LLMUnavailableError as exc:
            error = f"LLM unavailable: {exc}"
        except LLMOutputError as exc:
            error = f"LLM output problem: {exc}"
        wall = time.perf_counter() - start
        # Replace time spent reading cached responses with the real API time.
        latency = wall - ctx.usage.llm_wall_seconds + ctx.usage.llm_api_seconds
        return RAGResult(
            technique=self.key,
            question=question,
            answer=answer,
            chunks=ctx.final_chunks,
            trace=ctx.trace,
            usage=ctx.usage,
            latency_s=latency,
            error=error,
        )


# ---------------------------------------------------------------------------
# Command-line interface shared by every technique module
# ---------------------------------------------------------------------------


def print_result(result: RAGResult, show_trace: bool = False) -> None:
    print(f"\n=== {result.technique}: {result.question}\n")
    print("Retrieved chunks (final context):")
    for sc in result.chunks:
        preview = " ".join(sc.chunk.text.split())[:90]
        print(f"  {sc.rank:>2}. {sc.score:8.4f}  {sc.chunk.id:<45} {preview}")
    if show_trace:
        print("\nTrace:")
        for step in result.trace:
            print(f"  - {step.name}: {step.description}")
            if step.kind in ("text", "prompt") and isinstance(step.data, str):
                print(textwrap.indent(step.data[:1200], "      "))
            elif step.data is not None:
                print(textwrap.indent(json.dumps(step.data, indent=1, default=str)[:1200], "      "))
    print("\nAnswer:")
    print(textwrap.indent(result.answer or f"(no answer) {result.error}", "  "))
    u = result.usage
    print(
        f"\nLatency {result.latency_s:.2f}s · LLM calls {u.llm_calls} · tokens in/out {u.input_tokens}/{u.output_tokens}"
        f" · est. cost ${u.cost_usd:.5f}"
    )


def run_cli(pipeline_cls: type[BasePipeline], argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{pipeline_cls.number:02d} {pipeline_cls.title}: {pipeline_cls.summary}")
    parser.add_argument("question", help="the question to ask")
    parser.add_argument("--top-k", type=int, default=None, help="number of chunks to retrieve")
    parser.add_argument("--trace", action="store_true", help="print the intermediate steps")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args(argv)

    pipeline = pipeline_cls(top_k=args.top_k)
    pipeline.index(load_corpus(get_settings().data_dir))
    result = pipeline.query(args.question)
    if args.json:
        json.dump(result.to_dict(), sys.stdout, indent=2, default=str)
        print()
    else:
        print_result(result, show_trace=args.trace)
    return 0 if result.error is None else 1
