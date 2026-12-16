"""06 · Parent-document (small-to-big) retrieval: match small chunks, return their whole section.

Chunk size is a tug of war. Small chunks match a question precisely (one idea per vector),
but the answer often continues past the chunk boundary: step 3 of 4, half a table. Big
chunks keep the context but their vectors get blurry, so they match less precisely.

Small-to-big gets both. Every document is cut into sections at its headings (the
**parents**, up to 3,000 characters), and each section into small 300-character
**children**. Only the children are embedded and searched. Each matching child is then
swapped for its parent section, so the LLM reads the complete passage. Several children
from the same section collapse into one parent, which keeps the best child's score.

Trade-offs: the LLM reads much more text (more tokens, more cost, and more irrelevant
sentences around the answer). It works best when documents have meaningful headings.
"""

from __future__ import annotations

from rag_patterns.core.chunking import parent_child_chunks
from rag_patterns.core.types import Chunk, Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, rows, run_cli

PARENT_MAX_CHARS = 3000
CHILD_SIZE = 300
CHILD_OVERLAP = 50


class ParentDocumentRAG(BasePipeline):
    key = "parent_document"
    number = 6
    title = "Parent-document (small-to-big)"
    summary = "Search small 300-character chunks, then hand the LLM the whole section each one came from."
    child_candidates = 30

    def _build_index(self, docs: list[Document]) -> None:
        self.parents: dict[str, Chunk] = {}
        self.children: list[Chunk] = []
        for doc in docs:
            parents, children = parent_child_chunks(doc, PARENT_MAX_CHARS, CHILD_SIZE, CHILD_OVERLAP)
            self.parents.update({p.id: p for p in parents})
            self.children.extend(children)
        self.store = self.build_vector_store(self.children)

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        child_hits = self.store.search(self.embedder.embed_query(question), k=self.child_candidates)
        ctx.step(
            "1. Search the small chunks (children)",
            f"{len(self.children)} child chunks of ~{CHILD_SIZE} characters are searched; the top 10 of "
            f"{self.child_candidates} are shown. Small chunks give precise matches.",
            kind="ranking",
            data=rows(child_hits, 10),
        )
        results: list[ScoredChunk] = []
        seen: dict[str, ScoredChunk] = {}
        for hit in child_hits:
            parent_id = hit.chunk.metadata["parent_id"]
            if parent_id in seen:
                seen[parent_id].extra["children_matched"] += 1
                continue
            parent = self.parents[parent_id]
            sc = ScoredChunk(
                chunk=parent,
                score=hit.score,
                rank=len(results) + 1,
                source="parent",
                extra={
                    "matched_child": hit.chunk.id,
                    "child_rank": hit.rank,
                    "children_matched": 1,
                    "parent_chars": len(parent.text),
                },
            )
            seen[parent_id] = sc
            results.append(sc)
            if len(results) == self.top_k:
                break
        ctx.step(
            "2. Swap each child for its parent section",
            "Each matching child is replaced by the whole section it belongs to. Children from a section that is "
            "already in the list are merged into it ('children_matched'). Score = best child's cosine similarity.",
            kind="ranking",
            data=rows(results),
        )
        if results:
            best = results[0]
            child = next(h.chunk for h in child_hits if h.chunk.id == best.extra["matched_child"])
            ctx.step(
                "3. Small chunk matched vs parent section returned (best result)",
                f"The child is {len(child.text)} characters; the parent section is {len(best.chunk.text)} characters.",
                kind="comparison",
                data={
                    "left_title": f"Matched child: {child.id}",
                    "left": "```text\n" + child.text + "\n```",
                    "right_title": f"Returned parent: {best.chunk.id} ({best.chunk.section})",
                    "right": "```text\n" + best.chunk.text + "\n```",
                },
            )
        total = sum(len(r.chunk.text) for r in results)
        ctx.step(
            "4. Context size",
            f"{len(results)} parent sections, {total:,} characters in total (naive RAG sends at most "
            f"{5 * 800:,} characters for 5 chunks).",
            kind="text",
        )
        return results


def main() -> int:
    return run_cli(ParentDocumentRAG)


if __name__ == "__main__":
    raise SystemExit(main())
