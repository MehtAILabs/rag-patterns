"""08 · Corrective RAG (CRAG): grade what was retrieved, retry or say "not found".

Naive RAG trusts its retriever blindly: whatever the top 5 chunks are, the LLM answers from
them, and irrelevant chunks invite made-up answers. Corrective RAG adds a check between
retrieval and generation:

1. Retrieve the top 5 chunks (plain vector search, as in naive RAG).
2. An LLM **grades** each chunk: does it help answer the question? (one call for all chunks)
3. Decide: if some chunks pass, answer from those only. If none pass, **rewrite the query**
   and search again (hybrid BM25 + vector search this time), then grade again.
4. If the retry also finds nothing relevant, answer "I couldn't find that…" without guessing.

(The original CRAG paper also falls back to web search; here the corpus is closed, so the
fallback is a second, different search and then an honest "not found".)

Trade-offs: at least one extra LLM call per question (up to three on a retry), and a strict
grader can throw away chunks that were partly useful, which hurts summary questions.
"""

from __future__ import annotations

from rag_patterns.core.bm25 import BM25Index
from rag_patterns.core.fusion import reciprocal_rank_fusion
from rag_patterns.core.generation import REFUSAL_TEXT
from rag_patterns.core.types import Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, rerank_positions, rows, run_cli

GRADE_SYSTEM = """You grade search results for GreenFields Co-op's question-answering assistant.
For each passage, decide whether it contains information that helps answer the question
(fully or partly). A passage on the same general topic that does not help answer this
specific question is NOT relevant. Give a short reason for each grade."""

GRADE_ITEM = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "relevant": {"type": "boolean"}},
    "required": ["reason", "relevant"],
    "additionalProperties": False,
}


def grade_schema(n: int) -> dict:
    """One required property per passage (p1, p2, ...), so the model must grade every passage.

    A plain array of grades lets the model stop early: in testing it sometimes graded 3 of 5.
    """
    labels = [f"p{i}" for i in range(1, n + 1)]
    return {
        "type": "object",
        "properties": {
            "grades": {
                "type": "object",
                "properties": {label: GRADE_ITEM for label in labels},
                "required": labels,
                "additionalProperties": False,
            }
        },
        "required": ["grades"],
        "additionalProperties": False,
    }


REWRITE_SYSTEM = """None of the passages found for a member's question were relevant. Write one new search query
for GreenFields Co-op's documents that might find the answer: use different words, the official terms a
co-op document would use, and keep any codes, names and numbers."""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}


def grade_prompt(question: str, chunks: list[ScoredChunk]) -> str:
    passages = "\n\n".join(
        f'<passage id="{c.chunk.id}" label="p{i}">\n{c.chunk.text}\n</passage>' for i, c in enumerate(chunks, start=1)
    )
    return f"Question: {question}\n\n{passages}\n\nGrade every passage (p1 to p{len(chunks)}), using its label."


class CorrectiveRAG(BasePipeline):
    key = "corrective"
    number = 8
    title = "Corrective RAG (grade → retry or 'not found')"
    summary = "An LLM grades each retrieved chunk; if none is relevant it retries with a rewritten query, else says 'not found'."
    needs_llm_to_retrieve = True
    retry_k = 8

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        self.store = self.build_vector_store(self.chunks)
        self.bm25 = BM25Index(self.chunks)

    def grade(self, question: str, chunks: list[ScoredChunk], ctx: QueryContext, label: str) -> list[ScoredChunk]:
        data, _ = self.llm.complete_json(
            grade_prompt(question, chunks), grade_schema(len(chunks)), system=GRADE_SYSTEM, max_tokens=4096, usage=ctx.usage
        )
        verdicts = data.get("grades", {})
        table = []
        for i, c in enumerate(chunks, start=1):
            g = verdicts.get(f"p{i}", {"relevant": False, "reason": "(the grader did not return a grade)"})
            c.extra["grade"] = "relevant" if g["relevant"] else "not relevant"
            table.append({"rank": c.rank, "chunk": c.chunk.id, "grade": "✅ relevant" if g["relevant"] else "❌ not relevant", "reason": g["reason"]})
        ctx.step(label, "One LLM call grades every chunk for this specific question.", kind="ranking", data=table)
        return [c for c in chunks if c.extra["grade"] == "relevant"]

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        """Search, grade, and retry once if nothing is relevant. Returns only relevant chunks (maybe none)."""
        first = self.store.search(self.embedder.embed_query(question), k=self.top_k)
        ctx.step(f"1. Vector search: top {self.top_k}", "Same first stage as naive RAG.", kind="ranking", data=rows(first))
        relevant = self.grade(question, first, ctx, "2. Grade each chunk")
        if relevant:
            ctx.step(
                "3. Decision: answer",
                f"{len(relevant)} of {len(first)} chunks were graded relevant. Only those go to the LLM; the rest are dropped.",
                kind="text",
            )
            return rerank_positions(relevant)

        data, _ = self.llm.complete_json(
            f"Question: {question}", REWRITE_SCHEMA, system=REWRITE_SYSTEM, max_tokens=1024, usage=ctx.usage
        )
        new_query = data["query"].strip() or question
        ctx.step(
            "3. Decision: retry with a rewritten query",
            "No chunk was graded relevant, so instead of answering from irrelevant text the LLM rewrites the query.",
            kind="text",
            data=f"> {new_query}",
        )
        keyword = self.bm25.search(new_query, k=20)
        vector = self.store.search(self.embedder.embed_query(new_query), k=20)
        second = reciprocal_rank_fusion({"bm25": keyword, "vector": vector}, k=60, top_n=self.retry_k)
        ctx.step(
            f"4. Retry: hybrid search (BM25 + vector) for the new query, top {self.retry_k}",
            "A different search method gives the retry a real chance to find other chunks.",
            kind="ranking",
            data=rows(second),
        )
        relevant = self.grade(question, second, ctx, "5. Grade the retry's chunks")
        if relevant:
            ctx.step("6. Decision: answer", f"The retry found {len(relevant)} relevant chunks.", kind="text")
            return rerank_positions(relevant)
        ctx.step(
            "6. Decision: not found",
            "Nothing relevant after the retry either, so the pipeline answers 'not found' without calling the "
            "answer step. This is how CRAG avoids made-up answers.",
            kind="text",
        )
        return []

    def run(self, question: str, ctx: QueryContext) -> str:
        chunks = self.retrieve(question, ctx)
        ctx.final_chunks = chunks
        if not chunks:
            return REFUSAL_TEXT
        return self.generate(question, chunks, ctx)


def main() -> int:
    return run_cli(CorrectiveRAG)


if __name__ == "__main__":
    raise SystemExit(main())
