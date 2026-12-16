"""Techniques 4–11.

Offline tests run the real retrieval code on the real corpus with real embedding models, but
replace the LLM with `ScriptedLLM` so the control flow can be checked without an API key
(e.g. "CRAG refuses without calling the answer step when nothing is relevant"). These tests do
NOT show that a technique works end to end; the `@pytest.mark.llm` tests at the bottom do.
"""

from __future__ import annotations

import json
import re

import pytest
from conftest import requires_llm
from helpers import ScriptedLLM, json_response, last_user_text, text_response, tool_response

from rag_patterns.core.generation import ANSWER_SYSTEM, REFUSAL_PREFIX, REFUSAL_TEXT
from rag_patterns.techniques import TECHNIQUES
from rag_patterns.techniques.agentic import MAX_TOOL_CALLS, AgenticRAG
from rag_patterns.techniques.base import QueryContext
from rag_patterns.techniques.contextual import ContextualRAG
from rag_patterns.techniques.corrective import CorrectiveRAG
from rag_patterns.techniques.graph_rag import GraphRAG
from rag_patterns.techniques.hyde import HydeRAG
from rag_patterns.techniques.multi_query import MultiQueryRAG
from rag_patterns.techniques.self_rag import SelfRAG, extract_citations

PASSAGE_ID = re.compile(r'<passage id="([^"]+)"')


def subset(docs, ids):
    return [d for d in docs if d.id in ids]


def is_answer_call(params) -> bool:
    return params.get("system") == ANSWER_SYSTEM


# ----------------------------------------------------------------------------- registry


def test_every_technique_is_registered_with_docstring_and_cli():
    assert list(TECHNIQUES) == [
        "naive", "hybrid", "rerank", "hyde", "multi_query", "parent_document",
        "contextual", "corrective", "self_rag", "graph_rag", "agentic",
    ]
    for number, (key, cls) in enumerate(TECHNIQUES.items(), start=1):
        assert cls.number == number and cls.key == key and cls.title and cls.summary
        module = __import__(cls.__module__, fromlist=["main"])
        assert callable(module.main), f"{key} has no CLI entry point"
        doc = module.__doc__ or ""
        assert len(doc.strip().splitlines()) >= 10, f"{key} needs a learner docstring"


# ----------------------------------------------------------------------------- 4. HyDE


def test_hyde_searches_with_original_rewrite_and_hypothetical(docs):
    llm = ScriptedLLM([
        json_response({
            "rewritten_query": "Granmaster CX-9 combine sieve overload warning",
            "hypothetical_answer": "Warning W-09 on the Granmaster CX-9 means the sieve is overloaded. Reduce ground speed and check the sieve settings.",
        })
    ])
    p = HydeRAG(llm=llm)
    p.index(docs)
    ctx = QueryContext()
    chunks = p.retrieve("the big green machine keeps beeping about the sieve", ctx)
    assert len(chunks) == 5
    assert set(chunks[0].extra) == {"original_rank", "rewritten_rank", "hyde_rank"}
    assert any(c.chunk.doc_id == "equipment-granmaster-cx9-combine" for c in chunks)
    assert len(llm.requests) == 1 and llm.requests[0]["json_schema"] is not None
    assert ctx.trace[0].kind == "columns" and len(ctx.trace[0].data["columns"]) == 3


# ----------------------------------------------------------------------------- 5. multi-query


def test_multi_query_fuses_one_search_per_sub_query(docs):
    llm = ScriptedLLM([json_response({"queries": [
        "How many days ahead can Associate Members book the Granmaster CX-9 combine?",
        "Granmaster CX-9 combine hire price per hectare",
    ]})])
    p = MultiQueryRAG(llm=llm)
    p.index(docs)
    ctx = QueryContext()
    q = "How far in advance can an Associate Member book the Granmaster CX-9 combine, and what does it cost per hectare?"
    chunks = p.retrieve(q, ctx)
    assert len(chunks) == 5
    assert set(chunks[0].extra) == {"q0_rank", "q1_rank", "q2_rank"}
    assert [r["text"] for r in ctx.trace[0].data][0] == q, "q0 is the original question"
    per_query = {col["title"]: col["value"] for col in ctx.trace[1].data["columns"]}
    assert per_query["q2"][0]["chunk"] == "pricing-2026#c02", "the price sub-query finds the price list"

    # Documented limitation: RRF rewards agreement. A chunk found by one query only (even at rank 1)
    # scores 1/61, less than any chunk that two queries both rank in their top 60, so the price list,
    # found only by q2, does not survive into the fused top 5 here.
    assert "pricing-2026#c02" not in [c.chunk.id for c in chunks]
    assert all(sum(v is not None for v in c.extra.values()) >= 2 for c in chunks)


# ----------------------------------------------------------------------------- 6. parent document


def test_parent_document_returns_whole_section_for_small_match(indexed):
    p = indexed("parent_document")
    ctx = QueryContext()
    chunks = p.retrieve("What cleaning steps must the Tuberlift TL-2 go through before leaving a blight-affected field?", ctx)
    tl2 = next(c for c in chunks if c.chunk.doc_id == "equipment-tuberlift-tl2-harvester")
    for step in ["Scrape off soil", "Pressure-wash", "Virkon S", "signs the wash-down log"]:
        assert step in tl2.chunk.text
    assert tl2.extra["matched_child"].startswith(tl2.chunk.id + ".c")
    assert len(tl2.chunk.text) > 4 * 300
    assert any(s.kind == "comparison" for s in ctx.trace)
    # naive RAG only gets the tail of that section, without the steps
    naive = indexed("naive").retrieve("What cleaning steps must the Tuberlift TL-2 go through before leaving a blight-affected field?", QueryContext())
    naive_tl2 = [c.chunk.text for c in naive if c.chunk.doc_id == "equipment-tuberlift-tl2-harvester"]
    assert naive_tl2 and not any("Scrape off soil" in t for t in naive_tl2)


def test_parent_document_demo_limitation(indexed):
    q = "Summarize the main decisions made at the 2026 AGM."
    parent_docs = {c.chunk.doc_id for c in indexed("parent_document").retrieve(q, QueryContext())}
    naive_docs = {c.chunk.doc_id for c in indexed("naive").retrieve(q, QueryContext())}
    assert "minutes-2026-05-20-agm" not in parent_docs
    assert "minutes-2026-05-20-agm" in naive_docs


# ----------------------------------------------------------------------------- 7. contextual


def test_contextual_embeds_context_plus_chunk(docs):
    def script(params):
        title = re.search(r'<document title="([^"]+)"', params["system"][1]["text"]).group(1)
        return text_response(f"This chunk is from the {title}.")

    llm = ScriptedLLM(script)
    zone_docs = subset(docs, {"irrigation-schedule-zone-a", "irrigation-schedule-zone-b", "irrigation-schedule-zone-c", "irrigation-schedule-zone-d-orchard"})
    p = ContextualRAG(llm=llm)
    p.index(zone_docs)
    assert len(llm.requests) == len(p.chunks) == p.index_usage.llm_calls
    assert all(c.metadata["context"].startswith("This chunk is from the") for c in p.chunks)
    assert all(r["system"][1].get("cache_control") for r in llm.requests), "the document is a cached prefix"
    ctx = QueryContext()
    hits = p.retrieve("Which zone draws water through gate S2 and on which days?", ctx)
    assert hits[0].chunk.doc_id == "irrigation-schedule-zone-b"
    assert "rank_without_context" in hits[0].extra
    assert ctx.trace[0].kind == "comparison"


# ----------------------------------------------------------------------------- 8. corrective


def test_corrective_refuses_without_answer_call_when_nothing_is_relevant(docs):
    def script(params):
        schema = params["json_schema"] or {}
        if "grades" in schema.get("properties", {}):
            ids = PASSAGE_ID.findall(last_user_text(params))
            assert schema["properties"]["grades"]["required"] == [f"p{n}" for n in range(1, len(ids) + 1)]
            return json_response({"grades": {f"p{n}": {"reason": "about something else", "relevant": False} for n in range(1, len(ids) + 1)}})
        if "query" in schema.get("properties", {}):
            return json_response({"query": "crop insurance cover for members"})
        raise AssertionError("the answer step must not be called")

    llm = ScriptedLLM(script)
    p = CorrectiveRAG(llm=llm)
    p.index(docs)
    result = p.query("Does GreenFields Co-op offer crop insurance to its members?")
    assert result.answer == REFUSAL_TEXT and result.error is None
    assert result.chunks == []
    assert result.usage.llm_calls == 3  # grade, rewrite, grade again
    names = [s.name for s in result.trace]
    assert any("retry" in n for n in names) and any("not found" in n for n in names)


def test_corrective_answers_only_from_relevant_chunks(docs):
    keep: list[str] = []

    def script(params):
        if is_answer_call(params):
            ids = PASSAGE_ID.findall(last_user_text(params))
            assert ids == keep, "only chunks graded relevant reach the answer step"
            return text_response(f"24 hours [{ids[0]}].")
        ids = PASSAGE_ID.findall(last_user_text(params))
        keep[:] = [i for i in ids if i.startswith("policy-chemical-safety")]
        return json_response({"grades": {f"p{n}": {"reason": "-", "relevant": i in keep} for n, i in enumerate(ids, start=1)}})

    p = CorrectiveRAG(llm=ScriptedLLM(script))
    p.index(docs)
    result = p.query("What is the re-entry interval after a field has been sprayed with mancozeb?")
    assert keep and [c.chunk.id for c in result.chunks] == keep
    assert result.answer.startswith("24 hours") and result.usage.llm_calls == 2


# ----------------------------------------------------------------------------- 9. self-RAG


def test_citation_parsing():
    assert extract_citations("A [crop-potatoes#c02]. B [pricing-2026#c01][crop-potatoes#c02].") == ["crop-potatoes#c02", "pricing-2026#c01"]


def test_self_rag_regenerates_once_when_a_claim_is_unsupported(docs):
    answers = iter(["The interval is 48 hours [{id}].", "The interval is 24 hours [{id}]."])
    checks = iter([False, True])

    def script(params):
        if is_answer_call(params):
            ids = PASSAGE_ID.findall(last_user_text(params))
            if "reviewer" in last_user_text(params):
                assert "48 hours" in last_user_text(params), "the feedback names the unsupported claim"
            return text_response(next(answers).format(id=ids[0]))
        ok = next(checks)
        claim = "The interval is 24 hours." if ok else "The interval is 48 hours."
        return json_response({"claims": [{"claim": claim, "cited_chunks": ["x"], "supported": ok, "explanation": "table says 24 hours"}]})

    p = SelfRAG(llm=ScriptedLLM(script))
    p.index(docs)
    result = p.query("What is the re-entry interval after a field has been sprayed with mancozeb?")
    assert result.answer.startswith("The interval is 24 hours")
    assert result.usage.llm_calls == 4  # answer, check, revised answer, check
    names = [s.name for s in result.trace]
    assert any("not grounded" in n for n in names) and any("Final verdict" in n for n in names)


def test_self_rag_flags_citations_to_chunks_that_were_not_retrieved(docs):
    def script(params):
        if is_answer_call(params):
            return text_response("The fee is $240 [made-up-doc#c99].")
        return json_response({"claims": [{"claim": "The fee is $240.", "cited_chunks": ["made-up-doc#c99"], "supported": True, "explanation": "-"}]})

    p = SelfRAG(llm=ScriptedLLM(script))
    p.index(docs)
    result = p.query("What is the annual fee for a Full Member?")
    citation_step = next(s for s in result.trace if s.name == "2. Citation check")
    assert citation_step.data[0]["retrieved?"].startswith("❌")
    assert result.usage.llm_calls == 4, "an invalid citation also triggers one rewrite"


# ----------------------------------------------------------------------------- 10. GraphRAG


FACT_LINE = re.compile(r"^f(\d+): (.*)$", re.M)


def graph_script(params):
    """Rule-based stand-in for the LLM: entity extraction, and picking the facts that mention the
    trial or its farm's owner. Enough structure to test the 2-hop retrieval."""
    text = last_user_text(params)
    if "fact_ids" in (params["json_schema"] or {}).get("properties", {}):
        picked = [f"f{n}" for n, fact in FACT_LINE.findall(text) if "Joseph Mbeki" in fact or "Copperfield" in fact]
        return json_response({"reasoning": "the trial's farm, then who farms it", "fact_ids": picked})
    entities, relations = [], []

    def ent(name, etype):
        entities.append({"name": name, "type": etype, "description": f"{name} ({etype})"})

    if "Copperfield" in text and "Plot 7" in text:
        ent("Copperfield barley trial", "meeting_or_event")
        ent("Cedar Hollow Farm", "farm")
        relations.append({"source": "Copperfield barley trial", "relation": "takes place at", "target": "Cedar Hollow Farm"})
    if "Joseph Mbeki" in text and "Cedar Hollow Farm" in text:
        ent("Joseph Mbeki", "person")
        ent("Cedar Hollow Farm", "farm")
        relations.append({"source": "Cedar Hollow Farm", "relation": "farmed by", "target": "Joseph Mbeki"})
    return json_response({"entities": entities, "relations": relations})


def test_graph_rag_follows_two_hops_across_documents(docs):
    corpus = subset(docs, {"minutes-2026-09-16-board", "directory-staff-and-contacts", "crop-malting-barley", "crop-winter-wheat"})
    p = GraphRAG(llm=ScriptedLLM(graph_script))
    p.index(corpus)
    assert p.graph.has_edge("copperfield barley trial", "cedar hollow farm")
    assert p.graph.has_edge("cedar hollow farm", "joseph mbeki")
    ctx = QueryContext()
    chunks = p.retrieve("Who owns the farm where the Copperfield barley trial will take place?", ctx)
    seeds = [r["entity"] for r in ctx.trace[0].data]
    assert "Copperfield barley trial" in seeds
    graph_step = ctx.trace[1]
    assert graph_step.kind == "graph" and "joseph mbeki" in graph_step.data["dot"]
    picked = [r for r in ctx.trace[2].data if r["picked"]]
    assert {r["from section"].split("#")[0] for r in picked} == {"minutes-2026-09-16-board", "directory-staff-and-contacts"}
    # The sections of the picked facts come first (taking turns with vector search), so the staff
    # directory is in the context even though vector search alone does not rank it.
    assert {"minutes-2026-09-16-board", "directory-staff-and-contacts"} <= {c.chunk.doc_id for c in chunks[:4]}
    assert chunks[0].extra["graph_rank"] == 1
    assert chunks[-1].chunk.id == "knowledge-graph#facts"
    assert "Joseph Mbeki" in chunks[-1].chunk.text and len(chunks) == p.top_k + 1


# ----------------------------------------------------------------------------- 11. agentic


@pytest.fixture(scope="module")
def agent(docs):
    p = AgenticRAG(llm=ScriptedLLM(graph_script))
    p.index(docs)  # builds the GraphRAG index for graph_lookup with the rule-based extractor
    return p


def test_agent_runs_tool_loop_and_cites_what_it_found(agent):
    def script(params):
        msgs = params["messages"]
        if len(msgs) == 1:
            return tool_response("search_documents", {"query": "ALARM 3", "method": "keyword"}, "t1")
        if len(msgs) == 3:
            return tool_response("search_documents", {"query": "Equipment & Workshop Manager extension", "method": "hybrid_rerank", "k": 3}, "t2")
        results = json.loads(msgs[-1]["content"][0]["content"])
        return text_response(f"Call the Equipment & Workshop Manager [{results[0]['chunk_id']}].")

    agent.llm = ScriptedLLM(script)
    result = agent.query("Who should I call if a pivot irrigating Zone A stops with ALARM 3?")
    steps = result.trace[0].data
    assert [s["title"] for s in steps] == ["search_documents", "search_documents", "Final answer"]
    assert result.usage.llm_calls == 3
    cited = extract_citations(result.answer)
    assert result.chunks[0].chunk.id == cited[0] and result.chunks[0].extra["cited"]
    assert len(result.chunks) <= 10


def test_agent_tool_budget_is_enforced(agent):
    calls = {"tools": 0}

    def script(params):
        last = params["messages"][-1]["content"]
        if isinstance(last, list) and "budget used up" in json.dumps(last):
            return text_response(REFUSAL_TEXT)
        calls["tools"] += 1
        return tool_response("search_documents", {"query": f"query {calls['tools']}", "method": "vector"}, f"t{calls['tools']}")

    agent.llm = ScriptedLLM(script)
    result = agent.query("Something hard")
    executed = [s for s in result.trace[0].data if s["title"] == "search_documents" and s["output"] != "budget exhausted"]
    assert len(executed) == MAX_TOOL_CALLS
    assert result.answer == REFUSAL_TEXT


def test_agent_tools_directly(agent):
    seen = {}
    text, _ = agent.call_tool("search_documents", {"query": "E-47", "method": "keyword", "k": 3}, seen)
    assert "equipment-aquamist-sp200-sprayer" in text and 1 <= len(seen) <= 3  # BM25 drops chunks without the word
    first = next(iter(seen))
    text, _ = agent.call_tool("read_section", {"chunk_id": first}, seen)
    assert json.loads(text)["section_id"].startswith(first.split("#")[0])
    text, _ = agent.call_tool("graph_lookup", {"entity": "Cedar Hollow Farm"}, seen)
    assert "Joseph Mbeki" in text


# ----------------------------------------------------------------------------- live (needs API key)

LIVE_CASES = [
    ("hyde", "the big green machine keeps beeping about the sieve", "equipment-granmaster-cx9-combine"),
    # Not the ALARM 3 question: whether the rewrites reach the staff directory there varies between runs
    # (4 of 9 fresh runs), so it is the demo, not the test.
    ("multi_query", "Can young farmers get a discount?", "policy-membership"),
    ("parent_document", "What cleaning steps must the Tuberlift TL-2 go through before leaving a blight-affected field?", "equipment-tuberlift-tl2-harvester"),
    ("contextual", "Which zone draws water through gate S2 and on which days?", "irrigation-schedule-zone-b"),
    ("corrective", "What is the re-entry interval after a field has been sprayed with mancozeb?", "policy-chemical-safety"),
    ("self_rag", "What is the re-entry interval after a field has been sprayed with mancozeb?", "policy-chemical-safety"),
    ("graph_rag", "Who owns the farm where the Copperfield barley trial will take place?", "directory-staff-and-contacts"),
    ("agentic", "Who should I call if a pivot irrigating Zone A stops with ALARM 3?", "directory-staff-and-contacts"),
]


@requires_llm
@pytest.mark.llm
@pytest.mark.parametrize("key,question,expected_doc", LIVE_CASES)
def test_live_end_to_end(indexed, key, question, expected_doc):
    result = indexed(key).query(question)
    assert result.error is None, result.error
    assert result.answer and not result.answer.startswith(REFUSAL_PREFIX)
    assert expected_doc in {c.chunk.doc_id for c in result.chunks}
    assert result.usage.llm_calls >= 1 and result.trace


@requires_llm
@pytest.mark.llm
@pytest.mark.parametrize("key", ["corrective", "self_rag", "agentic"])
def test_live_refusal(indexed, key):
    result = indexed(key).query("Does GreenFields Co-op offer crop insurance to its members?")
    assert result.error is None, result.error
    assert REFUSAL_PREFIX.lower() in result.answer.lower()


SUBGRAPH_ORDER_SCRIPT = """
import json, networkx as nx
from rag_patterns.techniques.graph_rag import GraphRAG
p = object.__new__(GraphRAG)
p.graph = nx.Graph()
names = [f"entity {i}" for i in range(60)]
for i, name in enumerate(names):
    p.graph.add_node(name, name=name.title(), type="other", description="", sections=set())
for i in range(59):
    for j in (i + 1, (i * 7) % 60):
        if i != j and not p.graph.has_edge(names[i], names[j]):
            rel = {"source": names[i].title(), "relation": f"links {i}-{j}", "target": names[j].title(), "section": f"doc#s{i:02d}"}
            p.graph.add_edge(names[i], names[j], relations=[rel])
hops = p.expand([names[0], names[30]])
print(json.dumps([p.subgraph_triples(hops), p.subgraph_triples(set(hops))]))
"""


def test_graph_rag_subgraph_facts_have_the_same_order_in_every_process():
    # The fact numbers the LLM sees come from this order, so it must not depend on Python's per-process
    # string hashing (networkx's subgraph view iterates over a set when the subgraph is small).
    import os
    import subprocess
    import sys

    outputs = set()
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        run = subprocess.run([sys.executable, "-c", SUBGRAPH_ORDER_SCRIPT], env=env, capture_output=True, text=True, check=True)
        outputs.add(run.stdout)
    assert len(outputs) == 1
    by_dict, by_set = json.loads(outputs.pop())
    assert len(by_dict) > 5 and sorted(map(json.dumps, by_dict)) == sorted(map(json.dumps, by_set))
