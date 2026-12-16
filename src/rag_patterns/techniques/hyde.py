"""04 · Query rewriting + HyDE: search with better queries than the one the user typed.

People ask questions in their own words ("the big green machine keeps beeping"), while
documents use official names ("Granmaster CX-9 combine, warning W-09"). Two LLM tricks
close the gap before we search:

1. **Query rewriting:** the LLM rewrites the question as a clear, specific search query.
2. **HyDE (Hypothetical Document Embeddings):** the LLM writes a short passage that *would*
   answer the question, as if taken from the co-op's documents. We embed that passage and
   search with it: an answer-shaped text often lands closer to real answers than a question does.

We search with the original question, the rewritten query and the hypothetical passage, then
merge the three rankings with reciprocal rank fusion. Trade-offs: one extra LLM call per
query (cost and latency), and the hypothetical passage can contain invented facts. They are
used only to search, never shown to the answer step, but they can still steer retrieval wrong.
"""

from __future__ import annotations

from rag_patterns.core.fusion import reciprocal_rank_fusion
from rag_patterns.core.types import Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, compact_rows, rows, run_cli

REWRITE_SYSTEM = """You help search the internal documents of GreenFields Co-op, a farmers' cooperative
(crops, pests and diseases, irrigation zones, shared equipment, policies, board minutes, prices).
Given a member's question, return:
- rewritten_query: one clear, specific search query. Expand slang and vague words into the
  terms a co-op document would use (e.g. "spuds" -> "potatoes"); keep any codes, names and numbers.
- hypothetical_answer: a short passage (3-5 sentences) written as if copied from a co-op
  document that answers the question. Use a plausible document style. Guessing details is fine:
  this passage is only used for searching, never shown to the member."""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "rewritten_query": {"type": "string"},
        "hypothetical_answer": {"type": "string"},
    },
    "required": ["rewritten_query", "hypothetical_answer"],
    "additionalProperties": False,
}


class HydeRAG(BasePipeline):
    key = "hyde"
    number = 4
    title = "Query rewriting + HyDE"
    summary = "An LLM rewrites the question and writes a hypothetical answer; we search with all three and fuse."
    needs_llm_to_retrieve = True
    candidates = 20

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        self.store = self.build_vector_store(self.chunks)

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        data, _ = self.llm.complete_json(question, REWRITE_SCHEMA, system=REWRITE_SYSTEM, max_tokens=2048, usage=ctx.usage)
        rewritten = data["rewritten_query"].strip() or question
        hypothetical = data["hypothetical_answer"].strip()
        ctx.step(
            "1. The LLM rewrites the question and imagines an answer",
            "One LLM call returns a rewritten search query and a hypothetical passage. The passage may contain "
            "invented details: it is only used to search.",
            kind="columns",
            data={
                "columns": [
                    {"title": "Original question", "value": f"> {question}"},
                    {"title": "Rewritten query", "value": f"> {rewritten}"},
                    {"title": "Hypothetical document (HyDE)", "value": f"> {hypothetical}"},
                ]
            },
        )
        original_hits = self.store.search(self.embedder.embed_query(question), k=self.candidates)
        rewritten_hits = self.store.search(self.embedder.embed_query(rewritten), k=self.candidates)
        # The hypothetical passage is document-shaped, so it is embedded like a document (no query prefix).
        hyde_hits = self.store.search(self.embedder.embed_documents([hypothetical])[0], k=self.candidates) if hypothetical else []
        ctx.step(
            "2. What each version retrieves",
            "Three separate vector searches (top 5 shown). Compare the original question's results with the others.",
            kind="columns",
            data={
                "columns": [
                    {"title": "Original question", "value": compact_rows(original_hits, 5)},
                    {"title": "Rewritten query", "value": compact_rows(rewritten_hits, 5)},
                    {"title": "Hypothetical document", "value": compact_rows(hyde_hits, 5)},
                ]
            },
        )
        rankings = {"original": original_hits, "rewritten": rewritten_hits}
        if hyde_hits:
            rankings["hyde"] = hyde_hits
        fused = reciprocal_rank_fusion(rankings, k=60, top_n=self.top_k)
        ctx.step(
            f"3. Reciprocal rank fusion of the three searches → top {self.top_k}",
            "Chunks found by several versions rise to the top. The columns show each chunk's rank in each search "
            "(empty = not in that search's top 20). These chunks go to the LLM with the ORIGINAL question.",
            kind="ranking",
            data=rows(fused),
        )
        return fused


def main() -> int:
    return run_cli(HydeRAG)


if __name__ == "__main__":
    raise SystemExit(main())
