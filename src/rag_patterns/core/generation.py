"""The shared "answer from context" step used by (almost) every technique.

Keeping one answer prompt for all techniques makes the comparison fair: differences in
answer quality come from *what was retrieved*, not from different prompts.
"""

from __future__ import annotations

from rag_patterns.core.llm import LLMClient
from rag_patterns.core.types import ScoredChunk, TokenUsage

REFUSAL_PREFIX = "I couldn't find"
REFUSAL_TEXT = "I couldn't find that in the GreenFields documents."

ANSWER_SYSTEM = f"""You are the assistant for GreenFields Co-op, a farmers' cooperative.
Answer the member's question using ONLY the context passages provided.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each sentence that uses a passage, cite it with its id in square brackets, e.g. [crop-potatoes#c02].
- If the passages do not contain the answer, reply exactly: "{REFUSAL_TEXT}" and nothing else.
- If they contain only part of the answer, give that part, then say what is missing, starting with "{REFUSAL_PREFIX}".
- Be concise: a few sentences or a short list. Keep numbers, codes and units exactly as written."""


def format_context(chunks: list[ScoredChunk]) -> str:
    """Render chunks as tagged passages. The id is what the model cites."""
    parts = []
    for sc in chunks:
        c = sc.chunk
        parts.append(f'<passage id="{c.id}" document="{c.title}" section="{c.section}">\n{c.text}\n</passage>')
    return "\n\n".join(parts)


def build_answer_prompt(question: str, chunks: list[ScoredChunk], extra_instructions: str = "") -> str:
    prompt = f"<context>\n{format_context(chunks)}\n</context>\n\nQuestion: {question}"
    if extra_instructions:
        prompt += f"\n\n{extra_instructions}"
    return prompt


def generate_answer(
    llm: LLMClient,
    question: str,
    chunks: list[ScoredChunk],
    usage: TokenUsage | None = None,
    extra_instructions: str = "",
) -> str:
    if not chunks:
        return REFUSAL_TEXT
    response = llm.complete(build_answer_prompt(question, chunks, extra_instructions), system=ANSWER_SYSTEM, max_tokens=4096, usage=usage)
    if response.stop_reason == "refusal" or not response.text:
        return REFUSAL_TEXT
    return response.text


def is_refusal(answer: str | None) -> bool:
    """Cheap check used in the UI; the eval uses the LLM judge instead."""
    return bool(answer) and answer.strip().startswith(REFUSAL_PREFIX)
