"""09 · Self-RAG-style answer check: verify every claim against the cited chunks, then fix.

Even with good chunks, an LLM can add a detail that is not in them, or cite the wrong
passage. This technique checks the answer *after* it is written:

1. Retrieve (plain vector search, as in naive RAG) and answer with `[chunk-id]` citations.
2. **Citation check (no LLM):** do the cited ids exist among the retrieved chunks?
3. **Groundedness check (LLM):** split the answer into claims; for each claim, is it
   supported by the chunks it cites?
4. If any claim is unsupported, **regenerate once**, telling the LLM which claims to drop
   or fix, then check the new answer again so the trace shows the final verdict.

The full Self-RAG paper trains a model to emit special "reflection" tokens while it writes;
here we keep the idea (retrieve, generate, critique) with ordinary prompts.

Trade-offs: two to four LLM calls per question instead of one. The check only verifies
what was retrieved: it can remove unsupported claims but cannot add facts retrieval missed.
"""

from __future__ import annotations

import re

from rag_patterns.core.generation import generate_answer, is_refusal
from rag_patterns.core.types import Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, rows, run_cli

CITATION_RE = re.compile(r"\[([^\[\]\s]+#[^\[\]\s]+)\]")

CHECK_SYSTEM = """You check answers written by GreenFields Co-op's assistant for groundedness.
Split the answer into its factual claims (one sentence or bullet each; skip filler).
For each claim list the passage ids it cites, and decide whether those passages support it.
A claim is supported only if the cited passages state it (or it follows directly from them).
Numbers, codes, names and units must match exactly. A claim with no citation is unsupported
unless it only says that information could not be found."""

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "cited_chunks": {"type": "array", "items": {"type": "string"}},
                    # The explanation comes before the verdict, so the verdict follows from it.
                    "explanation": {"type": "string"},
                    "supported": {"type": "boolean"},
                },
                "required": ["claim", "cited_chunks", "explanation", "supported"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


def extract_citations(answer: str) -> list[str]:
    seen: list[str] = []
    for cid in CITATION_RE.findall(answer or ""):
        if cid not in seen:
            seen.append(cid)
    return seen


def check_prompt(question: str, answer: str, chunks: list[ScoredChunk]) -> str:
    passages = "\n\n".join(f'<passage id="{c.chunk.id}">\n{c.chunk.text}\n</passage>' for c in chunks)
    return f"<passages>\n{passages}\n</passages>\n\nQuestion: {question}\n\n<answer>\n{answer}\n</answer>"


class SelfRAG(BasePipeline):
    key = "self_rag"
    number = 9
    title = "Self-RAG answer check"
    summary = "Answer, check every claim against its cited chunks, and rewrite once if something is unsupported."
    demo_needs_llm = True  # retrieval is the same as naive RAG; the check is the point

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        self.store = self.build_vector_store(self.chunks)

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        hits = self.store.search(self.embedder.embed_query(question), k=self.top_k)
        ctx.step(f"1. Vector search: top {self.top_k}", "Same retrieval as naive RAG.", kind="ranking", data=rows(hits))
        return hits

    def citation_check(self, answer: str, chunks: list[ScoredChunk], ctx: QueryContext, label: str) -> list[str]:
        retrieved = {c.chunk.id: c for c in chunks}
        cited = extract_citations(answer)
        table = [
            {
                "cited chunk": cid,
                "retrieved?": "✅ yes" if cid in retrieved else "❌ no (invalid citation)",
                "text (start)": " ".join(retrieved[cid].chunk.text.split())[:180] if cid in retrieved else "",
            }
            for cid in cited
        ]
        ctx.step(label, "Every [chunk-id] in the answer, checked against the retrieved chunks (no LLM needed).", kind="ranking", data=table)
        return [cid for cid in cited if cid not in retrieved]

    def groundedness_check(self, question: str, answer: str, chunks: list[ScoredChunk], ctx: QueryContext, label: str) -> list[dict]:
        data, _ = self.llm.complete_json(check_prompt(question, answer, chunks), CHECK_SCHEMA, system=CHECK_SYSTEM, max_tokens=4096, usage=ctx.usage)
        claims = data.get("claims", [])
        ctx.step(
            label,
            "One LLM call splits the answer into claims and checks each against the passages it cites.",
            kind="ranking",
            data=[
                {
                    "claim": c["claim"],
                    "cites": ", ".join(c.get("cited_chunks", [])),
                    "verdict": "✅ supported" if c["supported"] else "❌ unsupported",
                    "why": c.get("explanation", ""),
                }
                for c in claims
            ],
        )
        return [c for c in claims if not c["supported"]]

    def run(self, question: str, ctx: QueryContext) -> str:
        chunks = self.retrieve(question, ctx)
        ctx.final_chunks = chunks
        answer = self.generate(question, chunks, ctx)
        if is_refusal(answer) and not extract_citations(answer):
            ctx.step("2. Check skipped", "The answer is a refusal with no claims to verify.", kind="text")
            return answer
        invalid = self.citation_check(answer, chunks, ctx, "2. Citation check")
        unsupported = self.groundedness_check(question, answer, chunks, ctx, "3. Groundedness check")
        if not unsupported and not invalid:
            ctx.step("4. Verdict: grounded", "Every claim is supported by the chunk it cites. The answer is kept.", kind="text")
            return answer

        problems = [f"- Unsupported: {c['claim']} ({c.get('explanation', '')})" for c in unsupported]
        problems += [f"- Cites [{cid}], which is not one of the passages." for cid in invalid]
        feedback = (
            "A reviewer checked a previous answer to this question against the passages and found these problems:\n"
            + "\n".join(problems)
            + "\nWrite the answer again. Remove or correct those claims, use only facts stated in the passages, and cite them."
        )
        ctx.step(
            "4. Verdict: not grounded → regenerate once",
            "The answer is rewritten with the reviewer's feedback.",
            kind="text",
            data="\n".join(problems) + f"\n\n**First answer:**\n\n> {answer}",
        )
        revised = self.generate_with_feedback(question, chunks, feedback, ctx)
        self.citation_check(revised, chunks, ctx, "5. Citation check of the revised answer")
        still = self.groundedness_check(question, revised, chunks, ctx, "6. Groundedness check of the revised answer")
        ctx.step(
            "7. Final verdict",
            "All claims supported." if not still else f"{len(still)} claim(s) still unsupported; the revised answer is returned anyway.",
            kind="text",
        )
        return revised

    def generate_with_feedback(self, question: str, chunks: list[ScoredChunk], feedback: str, ctx: QueryContext) -> str:
        return generate_answer(self.llm, question, chunks, ctx.usage, extra_instructions=feedback)


def main() -> int:
    return run_cli(SelfRAG)


if __name__ == "__main__":
    raise SystemExit(main())
