"""07 · Contextual retrieval: let an LLM explain each chunk before it is embedded.

A chunk cut out of a document often loses what it is about. "Members may draw water on
Tuesdays and Fridays, 05:00–11:00" is useless to a search for "Zone B schedule" if the
chunk never says "Zone B": that was in the document's title, two screens up.

Contextual retrieval (introduced by Anthropic in 2024) fixes this at indexing time. For
every chunk, an LLM reads the whole document and the chunk and writes one or two
sentences that situate the chunk ("This chunk is from the Zone B irrigation schedule and
lists the weekly draw times…"). That context is prepended to the chunk *before
embedding*. Searching works exactly like naive RAG; only the vectors are better.

Trade-offs: one LLM call per chunk at indexing time (prompt caching makes the repeated
document cheap), so re-indexing costs money; the added context is LLM-written and could
be wrong. The answer step still reads the original chunk text, not the added context.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from rag_patterns.core.types import Chunk, Document, ScoredChunk, TokenUsage
from rag_patterns.techniques.base import BasePipeline, QueryContext, compact_rows, rows, run_cli

CONTEXT_SYSTEM = "You write short context notes that help a search engine find chunks of GreenFields Co-op documents."

CONTEXT_PROMPT = """Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>
Please give a short succinct context (one or two sentences) to situate this chunk within the overall document
for the purposes of improving search retrieval of the chunk. Name the document and what the chunk is about,
including any names, zones, codes or equipment the chunk depends on but does not mention.
Answer only with the succinct context and nothing else."""


class ContextualRAG(BasePipeline):
    key = "contextual"
    number = 7
    title = "Contextual retrieval"
    summary = "An LLM writes a sentence of context for every chunk before it is embedded."
    needs_llm_to_index = True
    workers = 8

    def _context_for_document(self, doc: Document, chunks: list[Chunk]) -> tuple[list[str], TokenUsage]:
        """One call per chunk; the document goes in a cached system block so repeats are cheap."""
        usage = TokenUsage()
        system = [
            {"type": "text", "text": CONTEXT_SYSTEM},
            {"type": "text", "text": f"<document title=\"{doc.title}\">\n{doc.text}\n</document>", "cache_control": {"type": "ephemeral"}},
        ]
        contexts = []
        for chunk in chunks:
            response = self.llm.complete(CONTEXT_PROMPT.format(chunk=chunk.text), system=system, max_tokens=1024, usage=usage)
            contexts.append(" ".join(response.text.split()))
        return contexts, usage

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        by_doc: dict[str, list[Chunk]] = {}
        for c in self.chunks:
            by_doc.setdefault(c.doc_id, []).append(c)
        doc_map = {d.id: d for d in docs}
        # Documents run in parallel; chunks of one document run in order so the cached prefix is reused.
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = list(pool.map(lambda item: self._context_for_document(doc_map[item[0]], item[1]), by_doc.items()))
        for (doc_id, chunks), (contexts, usage) in zip(by_doc.items(), results):
            self.index_usage.add(usage)
            for chunk, context in zip(chunks, contexts):
                chunk.metadata["context"] = context
        contextual_texts = [f"{c.metadata['context']}\n\n{c.text}" for c in self.chunks]
        self.store = self.build_vector_store(self.chunks, table="contextual", texts=contextual_texts)
        # The same chunks without context, only to show the difference in the trace.
        self.plain_store = self.build_vector_store(self.chunks, table="contextual_plain")

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        qv = self.embedder.embed_query(question)
        hits = self.store.search(qv, k=self.top_k)
        plain_hits = self.plain_store.search(qv, k=20)
        plain_rank = {h.chunk.id: h.rank for h in plain_hits}
        for h in hits:
            h.extra["rank_without_context"] = plain_rank.get(h.chunk.id)
        ctx.step(
            "1. Search with vs without the added context",
            "The same vector search over the same chunks, embedded without context (left, as in naive RAG) and with "
            "the LLM-written context prepended (right).",
            kind="comparison",
            data={
                "left_title": "Without context (plain chunk text)",
                "left": compact_rows(plain_hits, self.top_k),
                "right_title": "With context (contextual retrieval)",
                "right": compact_rows(hits, self.top_k),
            },
        )
        ctx.step(
            f"2. Top {self.top_k} with context",
            "'rank_without_context' is where the plain-text search ranked the same chunk (empty = not in its top 20).",
            kind="ranking",
            data=rows(hits),
        )
        ctx.step(
            "3. A chunk with and without its added context",
            "Only the text in bold was added; it was written once, at indexing time, by the LLM.",
            kind="ranking",
            data=[
                {"chunk": h.chunk.id, "added context": h.chunk.metadata.get("context", ""), "chunk text (start)": " ".join(h.chunk.text.split())[:160]}
                for h in hits
            ],
        )
        best = hits[0] if hits else None
        if best is not None:
            ctx.step(
                f"4. Best chunk as embedded: {best.chunk.id}",
                "This exact text was turned into the chunk's vector.",
                kind="text",
                data=f"**{best.chunk.metadata.get('context', '')}**\n\n```text\n{best.chunk.text}\n```",
            )
        return hits


def main() -> int:
    return run_cli(ContextualRAG)


if __name__ == "__main__":
    raise SystemExit(main())
