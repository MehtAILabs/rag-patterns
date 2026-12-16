"""10 · GraphRAG: build a knowledge graph of entities and relations, retrieve along its edges.

Multi-hop questions chain facts from different documents: "Who owns the farm where the
Copperfield barley trial will take place?" needs (trial → Plot 7 at Cedar Hollow Farm)
from the board minutes *and* (Joseph Mbeki → farms → Cedar Hollow Farm) from the staff
directory. A vector search for the question finds the first fact but rarely the second.

1. Indexing: an LLM reads every document section and extracts **entities** (people, farms,
   zones, equipment, crops, diseases, …) and **relations** between them. Entities with the
   same name are merged into one node, which is what links the documents together.
2. Querying: find the graph entities mentioned in the question (by name or by embedding
   similarity, no LLM), expand **two hops** along the edges, then one LLM call reads the
   subgraph's facts and **picks the ones that answer the question**, step by step. The
   sections those facts came from take turns with an ordinary vector search to fill the
   context, and the picked facts are added as one extra passage.

Trade-offs: indexing costs one LLM call per section, extraction is imperfect (missed or
duplicated entities, vague relation names), each question costs one extra LLM call, and the
graph adds little to simple lookups where vectors already work.
"""

from __future__ import annotations

import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import networkx as nx
import numpy as np

from rag_patterns.core.chunking import parent_child_chunks
from rag_patterns.core.types import Chunk, Document, ScoredChunk, TokenUsage
from rag_patterns.techniques.base import BasePipeline, QueryContext, compact_rows, rerank_positions, rows, run_cli

ENTITY_TYPES = [
    "person", "role", "organization", "farm", "zone", "place", "equipment", "crop_or_variety",
    "pest_or_disease", "policy_or_rule", "meeting_or_event", "service_or_product", "code", "other",
]

EXTRACT_SYSTEM = """You build a knowledge graph from the documents of GreenFields Co-op, a farmers' cooperative.
From the section you are given, extract:
- entities: the specific, named things in it (people, roles, organizations, farms, irrigation zones,
  places, equipment models, crops and varieties, pests and diseases, policies, meetings, services,
  codes such as PD-101 or E-47). Use the full official name as written (e.g. "Cedar Hollow Farm",
  "Granmaster CX-9"). Skip generic words like "members" or "the co-op" unless they are a named entity.
- relations: facts linking two of those entities, as short verb phrases in the direction they read
  (e.g. {"source": "Cedar Hollow Farm", "relation": "owned by", "target": "Joseph Mbeki"}).
Prefer relations that carry facts a member might ask about: ownership, location, responsibility,
schedules, prices, causes and treatments, decisions. Only use facts stated in the section."""

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {"type": "string", "enum": ENTITY_TYPES},
                    "description": {"type": "string"},
                },
                "required": ["name", "type", "description"],
                "additionalProperties": False,
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "relation": {"type": "string"},
                    "target": {"type": "string"},
                },
                "required": ["source", "relation", "target"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["entities", "relations"],
    "additionalProperties": False,
}

SELECT_SYSTEM = """You help answer a member's question from GreenFields Co-op's knowledge graph.
You get the question and numbered facts (source — relation → target) from the part of the graph around the
entities in the question. Pick the facts needed to answer it: at most 8, most important first. If the answer
needs several steps (A is linked to B, and B to C), pick a fact for every step. Pick none if no fact helps."""

SELECT_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "fact_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["reasoning", "fact_ids"],
    "additionalProperties": False,
}

TYPE_COLORS = {
    "person": "#f9d5e5", "role": "#f9d5e5", "organization": "#d5e8f9", "farm": "#d9f2d0", "zone": "#c9f0f0",
    "place": "#c9f0f0", "equipment": "#fde2c4", "crop_or_variety": "#e3f6c5", "pest_or_disease": "#f6c5c5",
    "policy_or_rule": "#e6dcf7", "meeting_or_event": "#efe6c8", "service_or_product": "#fde2c4", "code": "#eeeeee",
}


def norm(name: str) -> str:
    """Normalise an entity name for merging: case, punctuation and a leading 'the' are ignored."""
    s = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return re.sub(r"^the ", "", s)


class GraphRAG(BasePipeline):
    key = "graph_rag"
    number = 10
    title = "GraphRAG (knowledge graph + vector)"
    summary = "An LLM extracts entities and relations into a graph; questions are answered from the 2-hop subgraph plus vector search."
    needs_llm_to_index = True
    needs_llm_to_retrieve = True  # one call picks the useful facts from the subgraph
    workers = 8
    max_seeds = 6
    max_nodes = 40
    neighbours_per_node = 8
    hub_degree = 40  # do not expand *through* very connected nodes (they link everything to everything)
    max_facts = 150  # facts shown to the selection call, closest to the question's entities first
    max_picked = 8

    # ----- indexing -------------------------------------------------------------
    def _extract(self, section: Chunk) -> tuple[dict, TokenUsage]:
        usage = TokenUsage()
        prompt = f"Document: {section.title}\nSection: {section.section}\n\n<section>\n{section.text}\n</section>"
        data, _ = self.llm.complete_json(prompt, EXTRACT_SCHEMA, system=EXTRACT_SYSTEM, max_tokens=8192, usage=usage)
        return data, usage

    def _build_index(self, docs: list[Document]) -> None:
        self.sections: dict[str, Chunk] = {}
        children: list[Chunk] = []
        for doc in docs:
            parents, kids = parent_child_chunks(doc, 3000, 300, 50)
            self.sections.update({p.id: p for p in parents})
            children.extend(kids)
        self.children = children
        self.store = self.build_vector_store(children)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            extracted = list(pool.map(self._extract, self.sections.values()))
        self.graph = nx.Graph()
        self.section_entities: dict[str, set[str]] = defaultdict(set)
        for (section_id, section), (data, usage) in zip(self.sections.items(), extracted):
            self.index_usage.add(usage)
            for ent in data.get("entities", []):
                self._add_node(ent["name"], ent.get("type", "other"), ent.get("description", ""), section_id)
            for rel in data.get("relations", []):
                a = self._add_node(rel["source"], "other", "", section_id)
                b = self._add_node(rel["target"], "other", "", section_id)
                if a == b:
                    continue
                if not self.graph.has_edge(a, b):
                    self.graph.add_edge(a, b, relations=[])
                self.graph[a][b]["relations"].append(
                    {"source": self.graph.nodes[a]["name"], "relation": rel["relation"], "target": self.graph.nodes[b]["name"], "section": section_id}
                )
        self.node_ids = list(self.graph.nodes)
        texts = [f"{self.graph.nodes[n]['name']} ({self.graph.nodes[n]['type']}): {self.graph.nodes[n]['description']}" for n in self.node_ids]
        self.node_vectors = self.embedder.embed_documents(texts) if texts else np.zeros((0, 384))

    def _add_node(self, name: str, etype: str, description: str, section_id: str) -> str:
        key = norm(name)
        if not key:
            key = name
        if key not in self.graph:
            self.graph.add_node(key, name=name.strip(), type=etype, description=description.strip(), sections=set())
        node = self.graph.nodes[key]
        if node["type"] == "other" and etype != "other":
            node["type"] = etype
        if description and len(description) > len(node["description"]):
            node["description"] = description.strip()
        node["sections"].add(section_id)
        self.section_entities[section_id].add(key)
        return key

    # ----- querying -------------------------------------------------------------
    def link_entities(self, text: str, n_embedding: int = 3, min_similarity: float = 0.6) -> list[dict]:
        """Graph nodes mentioned in `text`: whole-name matches first, then the closest by embedding."""
        q = f" {norm(text)} "
        found: dict[str, dict] = {}
        for node in self.node_ids:
            if len(node) >= 3 and f" {node} " in q:
                found[node] = {"node": node, "matched_by": "name in question", "similarity": None}
        if len(self.node_ids):
            sims = self.node_vectors @ self.embedder.embed_query(text)
            for i in np.argsort(-sims)[: n_embedding * 3]:
                node = self.node_ids[i]
                if len([f for f in found.values() if f["matched_by"] == "embedding"]) >= n_embedding:
                    break
                if node not in found and sims[i] >= min_similarity:
                    found[node] = {"node": node, "matched_by": "embedding", "similarity": round(float(sims[i]), 3)}
        # Longer (more specific) names first; cap the number of seeds.
        ordered = sorted(found.values(), key=lambda f: (f["matched_by"] != "name in question", -len(f["node"])))
        return ordered[: self.max_seeds]

    def expand(self, seeds: list[str], hops: int = 2) -> dict[str, int]:
        """Nodes within `hops` of the seeds, mapped to their distance (0 for a seed)."""
        selected = {s: 0 for s in seeds}
        frontier = list(seeds)
        for hop in range(1, hops + 1):
            nxt = []
            for node in frontier:
                if self.graph.degree(node) > self.hub_degree and node not in seeds:
                    continue
                neighbours = sorted(self.graph[node], key=lambda m: -len(self.graph[node][m]["relations"]))
                for m in neighbours[: self.neighbours_per_node]:
                    if m not in selected and len(selected) < self.max_nodes:
                        selected[m] = hop
                        nxt.append(m)
            frontier = nxt
        return selected

    def subgraph_triples(self, nodes: dict[str, int] | set[str]) -> list[dict]:
        """Every relation between two nodes of the subgraph; with hop distances, closest to the seeds first.

        The order must be the same in every run: it decides the fact numbers the LLM sees, and so the
        prompt (and its cache key). networkx's subgraph views iterate over a Python set, whose order
        changes between processes, so we walk the nodes in hop order (or sorted) ourselves.
        """
        order = list(nodes) if isinstance(nodes, dict) else sorted(nodes)
        inside = set(order)
        seen: set[frozenset] = set()
        triples = []
        for a in order:
            for b in self.graph[a]:
                pair = frozenset((a, b))
                if b in inside and pair not in seen:
                    seen.add(pair)
                    triples.extend(self.graph[a][b]["relations"])
        if isinstance(nodes, dict):
            def distance(t: dict) -> int:
                return min(nodes.get(norm(t["source"]) or t["source"], 9), nodes.get(norm(t["target"]) or t["target"], 9))

            triples.sort(key=distance)  # stable: keeps the walk order within the same distance
        return triples

    def to_dot(self, nodes: dict[str, int] | set[str], seeds: list[str], triples: list[dict], max_edges: int = 60) -> str:
        lines = [
            "graph G {",
            '  graph [rankdir=LR, fontsize=10, bgcolor="transparent"];',
            '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
            '  edge [fontname="Helvetica", fontsize=8, color="#888888"];',
        ]
        for n in (nodes if isinstance(nodes, dict) else sorted(nodes)):
            attrs = self.graph.nodes[n]
            color = TYPE_COLORS.get(attrs["type"], "#ffffff")
            pen = ', penwidth=3, color="#c0392b"' if n in seeds else ""
            label = attrs["name"].replace('"', "'")
            lines.append(f'  "{n}" [label="{label}", fillcolor="{color}"{pen}];')
        drawn = set()
        for t in triples[:max_edges]:
            a, b = norm(t["source"]) or t["source"], norm(t["target"]) or t["target"]
            key = (a, b, t["relation"])
            if key in drawn or a not in nodes or b not in nodes:
                continue
            drawn.add(key)
            rel = t["relation"].replace('"', "'")
            lines.append(f'  "{a}" -- "{b}" [label="{rel}"];')
        lines.append("}")
        return "\n".join(lines)

    def retrieve(self, question: str, ctx: QueryContext) -> list[ScoredChunk]:
        linked = self.link_entities(question)
        seeds = [f["node"] for f in linked]
        ctx.step(
            "1. Entities found in the question",
            "Graph nodes whose name appears in the question, plus the closest nodes by embedding similarity.",
            kind="ranking",
            data=[
                {
                    "entity": self.graph.nodes[f["node"]]["name"],
                    "type": self.graph.nodes[f["node"]]["type"],
                    "matched by": f["matched_by"],
                    "similarity": f["similarity"],
                    "connections": self.graph.degree(f["node"]),
                }
                for f in linked
            ],
        )
        hops = self.expand(seeds)
        nodes = set(hops)
        triples = self.subgraph_triples(hops)[: self.max_facts]
        ctx.step(
            "2. Subgraph: two hops from those entities",
            f"{len(nodes)} entities and {len(triples)} relations. Seed entities have a red border. Each relation "
            "remembers the section it was extracted from.",
            kind="graph",
            data={
                "dot": self.to_dot(hops, seeds, triples),
                "triples": [{"source": t["source"], "relation": t["relation"], "target": t["target"], "section": t["section"]} for t in triples[:60]],
            },
        )

        picked = self.pick_facts(question, triples, ctx) if triples else []

        # Graph ranking: the sections the picked facts came from, in the order the facts were picked.
        graph_ranked: list[ScoredChunk] = []
        for t in picked:
            if t["section"] in self.sections and t["section"] not in {c.chunk.id for c in graph_ranked}:
                graph_ranked.append(ScoredChunk(chunk=self.sections[t["section"]], score=1.0 / (len(graph_ranked) + 1), rank=len(graph_ranked) + 1, source="graph"))
        # Vector ranking of sections: search the small children, map each to its section.
        vector_ranked: list[ScoredChunk] = []
        seen = set()
        for hit in self.store.search(self.embedder.embed_query(question), k=40):
            pid = hit.chunk.metadata["parent_id"]
            if pid not in seen:
                seen.add(pid)
                vector_ranked.append(ScoredChunk(chunk=self.sections[pid], score=hit.score, rank=len(vector_ranked) + 1, source="vector"))
            if len(vector_ranked) == 20:
                break
        ctx.step(
            "4. Sections from the picked facts vs sections from vector search",
            "Left: the sections the picked facts were extracted from. Right: sections found by vector search over small chunks.",
            kind="comparison",
            data={"left_title": "From picked facts", "left": compact_rows(graph_ranked, 8), "right_title": "Vector", "right": compact_rows(vector_ranked, 8)},
        )
        fused = take_turns(graph_ranked, vector_ranked, self.top_k)
        ctx.step(
            f"5. Graph and vector take turns → top {self.top_k} sections",
            "The first section from the picked facts, then the first from vector search, and so on (duplicates "
            "skipped), so each side contributes its best. These go to the LLM, followed by the picked facts.",
            kind="ranking",
            data=rows(fused),
        )
        if picked:
            facts = "\n".join(f"- {t['source']} — {t['relation']} → {t['target']} (from {t['section']})" for t in picked)
            facts_chunk = Chunk(
                id="knowledge-graph#facts",
                doc_id="knowledge-graph",
                title="Knowledge graph facts",
                section="Facts extracted by an LLM from the documents, picked for this question",
                text=facts,
            )
            fused = rerank_positions(fused + [ScoredChunk(chunk=facts_chunk, score=0.0, source="graph")])
        return fused

    def pick_facts(self, question: str, triples: list[dict], ctx: QueryContext) -> list[dict]:
        listing = "\n".join(f"f{i}: {t['source']} — {t['relation']} → {t['target']}" for i, t in enumerate(triples, start=1))
        data, _ = self.llm.complete_json(
            f"Question: {question}\n\nFacts:\n{listing}", SELECT_SCHEMA, system=SELECT_SYSTEM, max_tokens=2048, usage=ctx.usage
        )
        picked: list[dict] = []
        for fid in data.get("fact_ids", []):
            m = re.fullmatch(r"f?(\d+)", fid.strip().lower())
            if m and 1 <= int(m.group(1)) <= len(triples) and triples[int(m.group(1)) - 1] not in picked:
                picked.append(triples[int(m.group(1)) - 1])
        picked = picked[: self.max_picked]
        picked_set = {id(t) for t in picked}
        table = [
            {"fact": f"f{i}", "picked": "✅" if id(t) in picked_set else "", "source": t["source"], "relation": t["relation"], "target": t["target"], "from section": t["section"]}
            for i, t in enumerate(triples, start=1)
        ]
        table.sort(key=lambda r: r["picked"] != "✅")
        ctx.step(
            "3. The LLM picks the facts that answer the question",
            f"One LLM call reads the {len(triples)} facts of the subgraph and picks {len(picked)}. Its reasoning: "
            f"{data.get('reasoning', '').strip()}",
            kind="ranking",
            data=table,
        )
        return picked


def take_turns(first: list[ScoredChunk], second: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
    """Interleave two rankings (first[0], second[0], first[1], …), skipping duplicates."""
    out: list[ScoredChunk] = []
    ids: set[str] = set()
    rank_in = {name: {c.chunk.id: c.rank for c in ranking} for name, ranking in (("graph", first), ("vector", second))}
    for i in range(max(len(first), len(second))):
        for ranking in (first, second):
            if i < len(ranking) and ranking[i].chunk.id not in ids and len(out) < top_n:
                c = ranking[i]
                ids.add(c.chunk.id)
                out.append(
                    ScoredChunk(
                        chunk=c.chunk,
                        score=c.score,
                        source=c.source,
                        extra={"graph_rank": rank_in["graph"].get(c.chunk.id), "vector_rank": rank_in["vector"].get(c.chunk.id)},
                    )
                )
    return rerank_positions(out)


def main() -> int:
    return run_cli(GraphRAG)


if __name__ == "__main__":
    raise SystemExit(main())
