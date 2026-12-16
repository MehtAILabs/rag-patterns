"""RAG Patterns: watch RAG techniques work, side by side.

Run with `make app` (or `uv run streamlit run src/rag_patterns/app/streamlit_app.py`).
URL parameters: `?technique=hybrid` preselects a technique, `?demo=1` turns on the demo banner.
"""

from __future__ import annotations

import os

import streamlit as st

from rag_patterns.app.demo_script import demo_caption
from rag_patterns.app.render import demo_banner, render_result
from rag_patterns.config import get_settings
from rag_patterns.core.llm import LLMUnavailableError
from rag_patterns.core.loader import load_corpus
from rag_patterns.core.types import RAGResult
from rag_patterns.techniques import TECHNIQUES
from rag_patterns.techniques.base import BasePipeline

st.set_page_config(page_title="RAG Patterns", page_icon="🌾", layout="wide")

settings = get_settings()
params = st.query_params
keys = list(TECHNIQUES)


@st.cache_resource(show_spinner=False)
def load_docs():
    return load_corpus(settings.data_dir)


@st.cache_resource(show_spinner=False)
def load_pipeline(key: str) -> BasePipeline:
    pipeline = TECHNIQUES[key]()
    pipeline.index(load_docs())
    return pipeline


def get_pipeline(key: str) -> BasePipeline | None:
    cls = TECHNIQUES[key]
    try:
        with st.spinner(f"Building the index for {cls.title} (first time only)…"):
            return load_pipeline(key)
    except LLMUnavailableError:
        st.error(
            f"{cls.title} needs the LLM to build its index, and ANTHROPIC_API_KEY is not set "
            "(and the needed responses are not in the local cache). Add the key to `.env` and restart the app."
        )
        return None


# --------------------------------------------------------------------------- sidebar

default_key = params.get("technique", keys[0])
if default_key not in keys:
    default_key = keys[0]

with st.sidebar:
    st.title("🌾 RAG Patterns")
    st.caption("Retrieval-Augmented Generation techniques on one fictional farm co-op corpus.")
    technique = st.selectbox(
        "Technique",
        keys,
        index=keys.index(default_key),
        format_func=lambda k: f"{TECHNIQUES[k].number:02d} · {TECHNIQUES[k].title}",
    )
    demo_mode = st.toggle("Demo mode (captions)", value=params.get("demo") == "1" or os.environ.get("RAG_DEMO_MODE") == "1")
    st.divider()
    if settings.has_api_key:
        st.success(f"LLM: `{settings.llm_model}`")
    else:
        st.warning(
            "ANTHROPIC_API_KEY is not set: retrieval and traces still work, but answers (and techniques "
            "that need an LLM to retrieve) only work for responses already in the local cache."
        )
    docs = load_docs()
    st.caption(f"Corpus: {len(docs)} documents in `data/`.")

cls = TECHNIQUES[technique]

# --------------------------------------------------------------------------- main

tab_one, tab_compare = st.tabs(["Explore one technique", "Compare techniques"])

with tab_one:
    st.header(f"{cls.number:02d} · {cls.title}")
    st.markdown(cls.summary)
    with st.expander("How this technique works"):
        import inspect

        st.markdown(inspect.getmodule(cls).__doc__ or "")

    with st.form("ask"):
        question = st.text_input("Your question", key="question", placeholder="e.g. What does error code E-47 mean on the sprayer?")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question.strip():
        pipeline = get_pipeline(technique)
        if pipeline is not None:
            with st.spinner(f"Running {cls.title}…"):
                st.session_state["result"] = pipeline.query(question.strip())

    result: RAGResult | None = st.session_state.get("result")
    if result is not None and result.technique == technique:
        st.caption(f"Result for: {result.question}")
        render_result(result)

    if demo_mode:
        shown = result if (result is not None and result.technique == technique) else None
        demo_banner(demo_caption(technique, shown.question if shown else None, shown is not None, settings.has_api_key))

with tab_compare:
    st.header("Compare techniques on one question")
    st.caption("Runs each selected technique on the same question and shows their answers and retrieved documents side by side.")
    picked = st.multiselect(
        "Techniques",
        keys,
        default=keys[:3],
        format_func=lambda k: f"{TECHNIQUES[k].number:02d} · {TECHNIQUES[k].title}",
    )
    with st.form("compare"):
        cq = st.text_input("Question", key="compare_question")
        go = st.form_submit_button("Compare", type="primary")
    if go and cq.strip() and picked:
        results = {}
        for key in picked:
            pipe = get_pipeline(key)
            if pipe is None:
                continue
            with st.spinner(f"Running {TECHNIQUES[key].title}…"):
                results[key] = pipe.query(cq.strip())
        st.session_state["compare"] = results
    for key, res in (st.session_state.get("compare") or {}).items():
        st.subheader(f"{TECHNIQUES[key].number:02d} · {TECHNIQUES[key].title}")
        render_result(res, compact=True)
        st.divider()
