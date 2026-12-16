"""03 · Reranking: retrieve 20 cheaply, re-order them with a cross-encoder, keep the top 5.

An embedding model squeezes each chunk into one vector *before* it ever sees the question,
so its similarity score is a rough guess. A cross-encoder reads the question and a chunk
*together* and outputs a relevance score: far more accurate, but too slow to run on every
chunk in the corpus.

So we use two stages: (1) vector search fetches 20 candidates (fast, high recall), then
(2) the cross-encoder `ms-marco-MiniLM-L-6-v2` scores all 20 and only the best 5 reach the
LLM (precise). The first stage here is the same vector search as Naive RAG, so any
difference in the eval is the reranker's doing.

Trade-off: adds ~0.1–0.5 s of CPU time per query, and it can only re-order what the first
stage found. If the right chunk is not in the 20 candidates, reranking cannot rescue it.
"""

from __future__ import annotations

from rag_patterns.core.reranker import get_reranker
from rag_patterns.core.types import Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, rows, run_cli


def movement(before: int, after: int) -> str:
    if before == after:
        return "="
    return f"↑{before - after}" if after < before else f"↓{after - before}"


class RerankRAG(BasePipeline):
    key = "rerank"
    number = 3
    title = "Reranking (retrieve 20 → cross-encoder → top 5)"
    summary = "Vector search for 20 candidates, then a cross-encoder picks the best 5."
    candidates = 20

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        self.store = self.build_vector_store(self.chunks)
        self.reranker = get_reranker()

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        candidates = self.store.search(self.embedder.embed_query(question), k=self.candidates)
        reranked = self.reranker.rerank(question, candidates, top_n=self.candidates)
        for sc in reranked:
            sc.extra["moved"] = movement(sc.extra["before_rank"], sc.rank)
        ctx.step(
            f"1. Vector search: {self.candidates} candidates",
            "Stage one casts a wide net with plain vector search (the same as Naive RAG).",
            kind="ranking",
            data=rows(candidates),
        )
        ctx.step(
            "2. Ranking before vs after the cross-encoder",
            "Stage two: the cross-encoder reads the question and each candidate together and gives a relevance "
            "score (a logit: higher is better, above 0 usually means relevant). 'before_rank' is the vector-search "
            f"rank; 'moved' shows how far the reranker moved it. Only the top {self.top_k} go to the LLM.",
            kind="comparison",
            data={
                "left_title": f"Before: vector top {self.top_k}",
                "left": rows(candidates, self.top_k),
                "right_title": f"After: cross-encoder top {self.top_k}",
                "right": rows(reranked, self.top_k),
            },
        )
        ctx.step(
            "3. Full reranked list",
            "All 20 candidates in their new order, with their old rank and score.",
            kind="ranking",
            data=rows(reranked),
        )
        return reranked[: self.top_k]


def main() -> int:
    return run_cli(RerankRAG)


if __name__ == "__main__":
    raise SystemExit(main())
