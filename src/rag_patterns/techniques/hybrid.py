"""02 · Hybrid search: BM25 keyword search + vector search, merged with reciprocal rank fusion.

Vector search understands meaning ("my spuds look sick" ≈ "potato disease") but is weak
at exact strings: error codes like "E-47", item codes like "SV-DRN-01", names and numbers.
Keyword search (BM25) is the opposite: it matches exact words and ignores meaning.

Hybrid search runs both on the same chunks, then merges the two ranked lists with
Reciprocal Rank Fusion (RRF): every chunk gets 1/(60 + rank) from each list it appears in,
and the sums decide the final order. RRF only looks at ranks, so the two very different
score scales never have to be compared. A chunk that both retrievers like rises to the top.

Trade-off: almost free (BM25 is very cheap), but RRF can also promote a chunk that one
retriever ranked highly for the wrong reason, e.g. a keyword match on a common word.
"""

from __future__ import annotations

from rag_patterns.core.bm25 import BM25Index
from rag_patterns.core.fusion import reciprocal_rank_fusion
from rag_patterns.core.types import Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, rows, run_cli


class HybridRAG(BasePipeline):
    key = "hybrid"
    number = 2
    title = "Hybrid search (BM25 + vector, RRF)"
    summary = "Run keyword and vector search, then merge the rankings with reciprocal rank fusion."
    candidates = 20  # how many results each retriever contributes to the fusion

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        self.store = self.build_vector_store(self.chunks)
        self.bm25 = BM25Index(self.chunks)

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        keyword_hits = self.bm25.search(question, k=self.candidates)
        vector_hits = self.store.search(self.embedder.embed_query(question), k=self.candidates)
        ctx.step(
            "1. Keyword search (BM25) vs vector search",
            "Both retrievers search the same chunks. BM25 scores exact word overlap (codes, names, numbers); "
            "vector search scores similarity of meaning. Top 10 of each are shown.",
            kind="comparison",
            data={
                "left_title": "BM25 keyword ranking (score = BM25)",
                "left": rows(keyword_hits, 10),
                "right_title": "Vector ranking (score = cosine similarity)",
                "right": rows(vector_hits, 10),
            },
        )
        fused = reciprocal_rank_fusion({"bm25": keyword_hits, "vector": vector_hits}, k=60, top_n=self.top_k)
        ctx.step(
            f"2. Reciprocal rank fusion → top {self.top_k}",
            "Each chunk scores 1/(60 + rank) for every list it appears in. The columns show the chunk's rank "
            "in each list (empty = not in that list's top 20). These chunks go to the LLM.",
            kind="ranking",
            data=rows(fused),
        )
        return fused


def main() -> int:
    return run_cli(HybridRAG)


if __name__ == "__main__":
    raise SystemExit(main())
