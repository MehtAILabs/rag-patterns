"""01 · Naive RAG: chunk → embed → top-k → answer.

The baseline every other technique is compared against.

1. Indexing: cut every document into ~800-character chunks (with a 100-character overlap),
   turn each chunk into a vector with a local embedding model, and store the vectors.
2. Querying: embed the question the same way, find the k chunks whose vectors are closest
   (highest cosine similarity), and give those chunks plus the question to the LLM.

Strengths: simple, fast, cheap, and surprisingly good when the question uses the same
words and ideas as the document. Weaknesses: exact codes and rare names are often
missed (embeddings capture meaning, not spelling), vague questions retrieve vague chunks,
and a chunk loses the context of the document it came from.
"""

from __future__ import annotations

from rag_patterns.core.types import Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, describe_vector, rows, run_cli


class NaiveRAG(BasePipeline):
    key = "naive"
    number = 1
    title = "Naive RAG"
    summary = "Embed the question, take the k most similar chunks, answer from them."

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        self.store = self.build_vector_store(self.chunks)

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        query_vector = self.embedder.embed_query(question)
        ctx.step(
            "1. Embed the question",
            "The local embedding model (bge-small-en-v1.5) turns the question into a vector. "
            "Chunks were embedded the same way when the index was built.",
            kind="text",
            data=describe_vector(query_vector),
        )
        hits = self.store.search(query_vector, k=self.top_k)
        ctx.step(
            f"2. Vector search: top {self.top_k} chunks",
            f"The {len(self.chunks)} chunk vectors are compared with the question vector. "
            "Score = cosine similarity (1.0 = same direction). These chunks go to the LLM.",
            kind="ranking",
            data=rows(hits),
        )
        return hits


def main() -> int:
    return run_cli(NaiveRAG)


if __name__ == "__main__":
    raise SystemExit(main())
