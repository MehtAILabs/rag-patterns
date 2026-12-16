"""05 · Multi-query retrieval / RAG-Fusion: ask the question several ways, merge the results.

One question can need facts from several places ("How far ahead can I book the combine,
and what does it cost?" needs the booking policy *and* the price list), and one phrasing
can miss documents that use different words. RAG-Fusion asks the LLM for several search
queries: rephrasings and, for multi-part questions, one sub-question per part.

Each query (plus the original question) runs its own vector search, and reciprocal rank
fusion merges the rankings: chunks found by several queries rise to the top, and a chunk
that only one sub-question finds still has a chance.

Trade-offs: one extra LLM call per query and several searches, so it is slower and costs
more than naive RAG. For a simple lookup it adds little, and off-target sub-queries can
push noise into the fused list.
"""

from __future__ import annotations

from rag_patterns.core.fusion import reciprocal_rank_fusion
from rag_patterns.core.types import Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, compact_rows, rows, run_cli

N_QUERIES = 4

QUERIES_SYSTEM = f"""You help search the internal documents of GreenFields Co-op, a farmers' cooperative
(crops, pests and diseases, irrigation zones, shared equipment, policies, board minutes, prices).
Write {N_QUERIES} different search queries for the member's question.
- If the question has several parts, write one focused query per part first.
- Use the remaining queries for rephrasings with the words a co-op document would use.
- Keep codes, names and numbers exactly as written. Each query is one line, no numbering."""

QUERIES_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


class MultiQueryRAG(BasePipeline):
    key = "multi_query"
    number = 5
    title = "Multi-query / RAG-Fusion"
    summary = "An LLM writes several search queries; each is searched and the rankings are fused."
    needs_llm_to_retrieve = True
    per_query = 10

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        self.store = self.build_vector_store(self.chunks)

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        data, _ = self.llm.complete_json(question, QUERIES_SCHEMA, system=QUERIES_SYSTEM, max_tokens=2048, usage=ctx.usage)
        queries = [q.strip() for q in data.get("queries", []) if q and q.strip()][:N_QUERIES]
        all_queries = [question] + [q for q in queries if q.lower() != question.lower()]
        ctx.step(
            "1. The LLM writes several search queries",
            f"q0 is the original question; q1–q{len(all_queries) - 1} come from one LLM call.",
            kind="ranking",
            data=[{"query": f"q{i}", "text": q} for i, q in enumerate(all_queries)],
        )
        vectors = [self.embedder.embed_query(q) for q in all_queries]
        rankings = {f"q{i}": self.store.search(v, k=self.per_query) for i, v in enumerate(vectors)}
        ctx.step(
            "2. One vector search per query",
            f"Each query retrieves its own top {self.per_query} (top 5 shown).",
            kind="columns",
            data={
                "columns": [
                    {"title": name, "note": all_queries[i], "value": compact_rows(hits, 5)}
                    for i, (name, hits) in enumerate(rankings.items())
                ]
            },
        )
        fused = reciprocal_rank_fusion(rankings, k=60, top_n=self.top_k)
        ctx.step(
            f"3. Reciprocal rank fusion → top {self.top_k}",
            "Each chunk scores 1/(60 + rank) for every query that found it. The q-columns show its rank for each "
            "query (empty = not found by that query). These chunks go to the LLM with the original question.",
            kind="ranking",
            data=rows(fused),
        )
        return fused


def main() -> int:
    return run_cli(MultiQueryRAG)


if __name__ == "__main__":
    raise SystemExit(main())
