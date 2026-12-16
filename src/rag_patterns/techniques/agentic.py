"""11 · Agentic RAG: an LLM agent decides how to search, looks at what it found, and repeats.

Every technique so far runs a fixed recipe. An agent instead gets the retrievers as
**tools** and decides, step by step, which one to call with which query:

- `search_documents(query, method)`: vector search, BM25 keyword search, or hybrid search
  followed by the cross-encoder reranker (techniques 1–3);
- `read_section(chunk_id)`: read the whole section a chunk came from (technique 6's idea);
- `graph_lookup(entity)`: the entity's relations in the knowledge graph (technique 10).

After each call the agent reads the results and either searches again (a different
method, a follow-up question for the second hop) or writes the final answer with
citations. A step budget (6 tool calls) keeps cost and latency bounded.

Trade-offs: the most flexible technique and often the best on multi-hop questions, but
also the slowest and most expensive (several LLM calls per question), and the least
predictable: the same question can take different paths.
"""

from __future__ import annotations

import json
from typing import Any

from rag_patterns.core.bm25 import BM25Index
from rag_patterns.core.fusion import reciprocal_rank_fusion
from rag_patterns.core.generation import REFUSAL_PREFIX, REFUSAL_TEXT
from rag_patterns.core.reranker import get_reranker
from rag_patterns.core.types import Chunk, Document, ScoredChunk
from rag_patterns.techniques.base import BasePipeline, QueryContext, rerank_positions, run_cli
from rag_patterns.techniques.graph_rag import GraphRAG
from rag_patterns.techniques.self_rag import extract_citations

MAX_TOOL_CALLS = 6
RESULT_TEXT_CHARS = 700

AGENT_SYSTEM = f"""You are the research assistant of GreenFields Co-op, a farmers' cooperative. Answer the member's
question using only information you find with your tools in the co-op's documents.

How to work:
- Search first. Pick the method that fits: "keyword" for exact codes, names and numbers (E-47, SV-DRN-01),
  "vector" for questions in everyday words, "hybrid_rerank" when unsure.
- For questions that chain facts (who owns the farm where X happens), search for the first fact, then
  search again for the next one. graph_lookup shows how a named entity is connected to others.
- Use read_section when a result is cut off or you need the rest of a list or table.
- You can make at most {MAX_TOOL_CALLS} tool calls. Stop searching as soon as you can answer.

Final answer rules:
- Use only facts from tool results. Cite the chunk ids you used in square brackets, e.g. [crop-potatoes#c02].
- If the documents do not contain the answer, reply exactly: "{REFUSAL_TEXT}"
- If they contain only part of it, give that part, then say what is missing, starting with "{REFUSAL_PREFIX}".
- Be concise. Keep numbers, codes and units exactly as written."""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_documents",
        "description": (
            "Search the GreenFields Co-op documents. Returns up to k chunks with their ids, document, section, score "
            "and text. method: 'vector' (meaning), 'keyword' (BM25 exact words, best for codes and names), or "
            "'hybrid_rerank' (both, re-ordered by a cross-encoder; slower, usually the most precise)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."},
                "method": {"type": "string", "enum": ["vector", "keyword", "hybrid_rerank"]},
                "k": {"type": "integer", "description": "Number of results, 1-8. Default 5."},
            },
            "required": ["query", "method"],
        },
    },
    {
        "name": "read_section",
        "description": "Return the full text of the document section that contains the given chunk id.",
        "input_schema": {
            "type": "object",
            "properties": {"chunk_id": {"type": "string", "description": "A chunk id from a search result, e.g. crop-potatoes#c03."}},
            "required": ["chunk_id"],
        },
    },
    {
        "name": "graph_lookup",
        "description": (
            "Look up a named entity (person, farm, zone, equipment, disease code, …) in the co-op's knowledge graph and "
            "return its relations to other entities, each with the section id it came from."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"entity": {"type": "string"}},
            "required": ["entity"],
        },
    },
]


class AgenticRAG(BasePipeline):
    key = "agentic"
    number = 11
    title = "Agentic RAG (tool-using agent)"
    summary = "An LLM agent picks among the retrievers (vector, keyword, reranked, section reader, graph) step by step."
    needs_llm_to_index = True  # the graph_lookup tool needs the GraphRAG index
    needs_llm_to_retrieve = True

    def _build_index(self, docs: list[Document]) -> None:
        self.chunks = self.naive_chunks(docs)
        self.by_id = {c.id: c for c in self.chunks}
        self.store = self.build_vector_store(self.chunks)
        self.bm25 = BM25Index(self.chunks)
        self.reranker = get_reranker()
        self.doc_map = {d.id: d for d in docs}
        self.graph_rag = GraphRAG(top_k=self.top_k, llm=self.llm)
        self.graph_rag.index(docs)
        self.index_usage.add(self.graph_rag.index_usage)
        self.sections = self.graph_rag.sections  # parent sections, ≤3,000 characters each

    # ----- tools ----------------------------------------------------------------
    def search_documents(self, query: str, method: str, k: int = 5) -> list[ScoredChunk]:
        k = max(1, min(int(k or 5), 8))
        if method == "keyword":
            return self.bm25.search(query, k=k)
        if method == "hybrid_rerank":
            fused = reciprocal_rank_fusion(
                {"bm25": self.bm25.search(query, k=20), "vector": self.store.search(self.embedder.embed_query(query), k=20)}, k=60
            )
            return self.reranker.rerank(query, fused[:20], top_n=k)
        return self.store.search(self.embedder.embed_query(query), k=k)

    def section_for(self, chunk_id: str) -> Chunk | None:
        chunk = self.by_id.get(chunk_id)
        if chunk is None:
            if chunk_id in self.sections:
                return self.sections[chunk_id]
            return None
        start = chunk.metadata["start"]
        for section in self.sections.values():
            if section.doc_id == chunk.doc_id and section.metadata["start"] <= start < section.metadata["end"]:
                return section
        return None

    def call_tool(self, name: str, args: dict[str, Any], seen: dict[str, ScoredChunk]) -> tuple[str, Any]:
        """Run one tool. Returns (text for the model, rows for the trace)."""
        if name == "search_documents":
            hits = self.search_documents(args.get("query", ""), args.get("method", "vector"), args.get("k", 5))
            for h in hits:
                seen.setdefault(h.chunk.id, h)
            results = [
                {
                    "chunk_id": h.chunk.id,
                    "document": h.chunk.title,
                    "section": h.chunk.section,
                    "score": round(float(h.score), 4),
                    "text": h.chunk.text[:RESULT_TEXT_CHARS] + ("…" if len(h.chunk.text) > RESULT_TEXT_CHARS else ""),
                }
                for h in hits
            ]
            trace = [{"rank": h.rank, "chunk": h.chunk.id, "score": round(float(h.score), 4), "preview": " ".join(h.chunk.text.split())[:100]} for h in hits]
            return json.dumps(results or "No results."), trace
        if name == "read_section":
            section = self.section_for(args.get("chunk_id", ""))
            if section is None:
                return f"Unknown chunk id: {args.get('chunk_id')}", "unknown chunk id"
            seen.setdefault(section.id, ScoredChunk(chunk=section, score=0.0, source="read_section"))
            text = json.dumps({"section_id": section.id, "document": section.title, "section": section.section, "text": section.text})
            return text, f"{section.id} · {section.title} › {section.section} ({len(section.text)} characters)"
        if name == "graph_lookup":
            linked = self.graph_rag.link_entities(args.get("entity", ""), n_embedding=1, min_similarity=0.55)
            if not linked:
                return "No matching entity in the knowledge graph.", "no match"
            node = linked[0]["node"]
            g = self.graph_rag.graph
            relations = [rel for m in g[node] for rel in g[node][m]["relations"]][:25]
            payload = {
                "entity": g.nodes[node]["name"],
                "type": g.nodes[node]["type"],
                "description": g.nodes[node]["description"],
                "relations": [{"fact": f"{r['source']} — {r['relation']} → {r['target']}", "section_id": r["section"]} for r in relations],
            }
            trace = [{"fact": f"{r['source']} — {r['relation']} → {r['target']}", "section": r["section"]} for r in relations]
            return json.dumps(payload), trace
        return f"Unknown tool {name}", None

    # ----- the agent loop ---------------------------------------------------------
    def run(self, question: str, ctx: QueryContext) -> str:
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        seen: dict[str, ScoredChunk] = {}
        steps: list[dict[str, Any]] = []
        tool_calls = 0
        answer = ""
        for _turn in range(MAX_TOOL_CALLS + 2):
            response = self.llm.create(messages, system=AGENT_SYSTEM, tools=TOOLS, max_tokens=4096, usage=ctx.usage)
            if response.text and response.tool_uses:
                steps.append({"title": "Agent's note", "output": response.text})
            if response.stop_reason != "tool_use" or not response.tool_uses:
                answer = response.text
                break
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for use in response.tool_uses:
                tool_calls += 1
                if tool_calls > MAX_TOOL_CALLS:
                    content, trace = "Tool budget used up. Answer now from what you have found.", "budget exhausted"
                else:
                    content, trace = self.call_tool(use["name"], use.get("input", {}), seen)
                steps.append({"title": f"{use['name']}", "input": json.dumps(use.get("input", {})), "output": trace})
                results.append({"type": "tool_result", "tool_use_id": use["id"], "content": content})
            messages.append({"role": "user", "content": results})
        else:
            answer = answer or f"{REFUSAL_PREFIX} an answer within the step budget."

        steps.append({"title": "Final answer", "output": answer or "(empty)"})
        ctx.step(
            f"Agent trace: {min(tool_calls, MAX_TOOL_CALLS)} tool call(s)",
            "Each step is a decision by the LLM: which tool, with which input, and what came back.",
            kind="steps",
            data=steps,
        )
        cited = [cid for cid in extract_citations(answer) if cid in seen]
        ordered = [seen[c] for c in cited] + [sc for cid, sc in seen.items() if cid not in cited]
        ctx.final_chunks = rerank_positions(ordered[: 2 * self.top_k])
        for sc in ctx.final_chunks:
            sc.extra["cited"] = sc.chunk.id in cited
        return answer.strip() or REFUSAL_TEXT

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        self.run(question, ctx)
        return ctx.final_chunks


def main() -> int:
    return run_cli(AgenticRAG)


if __name__ == "__main__":
    raise SystemExit(main())
