"""The Streamlit app runs, answers a question and renders every kind of trace step (offline)."""

from __future__ import annotations

import json
import pickle

from helpers import ScriptedLLM, json_response, text_response, tool_response
from streamlit.testing.v1 import AppTest
from test_techniques_advanced import graph_script

from rag_patterns.config import REPO_ROOT
from rag_patterns.techniques.agentic import AgenticRAG
from rag_patterns.techniques.graph_rag import GraphRAG
from rag_patterns.techniques.hyde import HydeRAG

APP = str(REPO_ROOT / "src" / "rag_patterns" / "app" / "streamlit_app.py")


def test_app_asks_a_question_and_shows_chunks_and_trace(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("RAG_ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("RAG_LLM_CACHE", "0")  # no cached answer either
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    assert at.selectbox[0].value == "naive"
    at.text_input(key="question").set_value("Which zone draws water through gate S2?")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert any("Result for: Which zone draws water through gate S2?" in c.value for c in at.caption)
    assert any("Retrieved chunks & trace" in e.label for e in at.expander)
    assert len(at.dataframe) >= 2  # chunk table + trace ranking
    assert any("No answer generated" in w.value for w in at.warning)  # no key: honest message


def test_every_trace_kind_renders(tmp_path, docs, indexed):
    results = []

    hyde = HydeRAG(llm=ScriptedLLM([
        json_response({"rewritten_query": "potato late blight symptoms", "hypothetical_answer": "Late blight (PD-101) shows dark, greasy patches."}),
        text_response("Report it within 24 hours [pest-pd101-late-blight#c02]."),
    ]))
    hyde.index(docs)
    results.append(hyde.query("my spuds have greasy patches"))  # columns, ranking, prompt

    results.append(indexed("parent_document").query("What cleaning steps must the Tuberlift TL-2 go through?"))  # comparison

    graph = GraphRAG(llm=ScriptedLLM(graph_script))
    graph.index([d for d in docs if d.id in {"minutes-2026-09-16-board", "directory-staff-and-contacts"}])
    graph.llm = ScriptedLLM([text_response("Joseph Mbeki [knowledge-graph#facts].")])
    results.append(graph.query("Who owns the farm where the Copperfield barley trial will take place?"))  # graph

    agent = AgenticRAG(llm=ScriptedLLM(lambda p: json_response({"entities": [], "relations": []})))
    agent.index(docs)

    def agent_script(params):
        if len(params["messages"]) == 1:
            return tool_response("search_documents", {"query": "E-47", "method": "keyword"}, "t1", text="Searching for the code.")
        found = json.loads(params["messages"][-1]["content"][0]["content"])
        return text_response(f"Blocked nozzle [{found[0]['chunk_id']}].")

    agent.llm = ScriptedLLM(agent_script)
    results.append(agent.query("What does E-47 mean?"))  # steps

    kinds = {step.kind for r in results for step in r.trace}
    assert {"columns", "ranking", "prompt", "comparison", "graph", "steps", "text"} <= kinds
    path = tmp_path / "results.pkl"
    path.write_bytes(pickle.dumps(results))

    script = f"""
import pickle
from rag_patterns.app.render import render_result
for r in pickle.loads(open({str(path)!r}, "rb").read()):
    render_result(r)
"""
    at = AppTest.from_string(script, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert len(at.expander) == len(results)
