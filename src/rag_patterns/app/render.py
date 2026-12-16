"""Streamlit rendering of a RAGResult: answer, chunk table and the step-by-step trace.

Kept separate from the app so it can be tested offline (tests/test_app.py) and reused.
Trace step kinds: ranking, comparison, columns, prompt, graph, steps, json, text.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from rag_patterns.core.generation import is_refusal
from rag_patterns.core.types import RAGResult, TraceStep


def df(rows_: list[dict]) -> None:
    if not rows_:
        st.caption("(nothing)")
        return
    frame = pd.DataFrame(rows_)
    config = {
        "rank": st.column_config.NumberColumn(width=45),
        "chunk": st.column_config.TextColumn(width=255),
        "preview": st.column_config.TextColumn(width="large"),
    }
    st.dataframe(frame, hide_index=True, width="stretch", column_config={k: v for k, v in config.items() if k in frame.columns})


def render_value(value) -> None:
    if isinstance(value, list) and value and isinstance(value[0], dict):
        df(value)
    elif isinstance(value, str):
        st.markdown(value)
    elif value is not None:
        st.json(value, expanded=False)


def render_step(step: TraceStep) -> None:
    st.markdown(f"#### {step.name}")
    if step.description:
        st.caption(step.description)
    data = step.data
    if step.kind == "ranking":
        df(data or [])
    elif step.kind == "comparison":
        left, right = st.columns(2)
        with left:
            st.markdown(f"**{data.get('left_title', '')}**")
            render_value(data.get("left"))
        with right:
            st.markdown(f"**{data.get('right_title', '')}**")
            render_value(data.get("right"))
    elif step.kind == "columns":
        cols = st.columns(len(data["columns"]))
        for col, item in zip(cols, data["columns"]):
            with col:
                st.markdown(f"**{item.get('title', '')}**")
                if item.get("note"):
                    st.caption(item["note"])
                render_value(item.get("value"))
    elif step.kind == "prompt":
        st.code(data or "", language="markdown", height=220, wrap_lines=True)
    elif step.kind == "graph":
        if data.get("dot"):
            st.graphviz_chart(data["dot"], width="stretch")
        df(data.get("triples", []))
    elif step.kind == "steps":
        for i, item in enumerate(data or [], start=1):
            st.markdown(f"**Step {i}: {item.get('title', '')}**")
            if item.get("input") is not None:
                st.code(str(item["input"]), language="json", wrap_lines=True)
            if item.get("output") is not None:
                render_value(item["output"])
    elif step.kind == "json":
        st.json(data, expanded=False)
    else:  # text
        if isinstance(data, str) and data:
            st.markdown(data)
        elif data is not None:
            render_value(data)


def render_result(result: RAGResult, compact: bool = False) -> None:
    answer_col, chunks_col = st.columns([5, 7], gap="large")
    with answer_col:
        st.markdown("### 💬 Answer")
        if result.answer:
            (st.warning if is_refusal(result.answer) else st.success)(result.answer)
        elif result.error:
            st.warning(f"No answer generated. {result.error}")
        u = result.usage
        st.markdown(
            f"⏱ **{result.latency_s:.2f} s** · 🔁 **{u.llm_calls}** LLM calls · "
            f"🔢 **{u.total_tokens:,}** tokens · 💲 **{u.cost_usd:.4f}** est."
        )
    with chunks_col:
        st.markdown("### 📄 Retrieved chunks")
        st.caption("The final context given to the LLM, best first. Score meaning depends on the technique (see trace).")
        df([{k: v for k, v in sc.as_row(preview_chars=90).items() if k != "document"} for sc in result.chunks])
    if compact:
        return
    with st.expander("🔍 Retrieved chunks & trace", expanded=False):
        st.markdown("Every intermediate step, in order.")
        for step in result.trace:
            render_step(step)
            st.divider()
        st.markdown("#### Full text of the retrieved chunks")
        for sc in result.chunks:
            st.markdown(f"**{sc.rank}. `{sc.chunk.id}`** · {sc.chunk.title} › {sc.chunk.section} · score {sc.score:.4f}")
            st.text(sc.chunk.text)


def demo_banner(text: str) -> None:
    st.markdown(
        f"""
        <style>
          .demo-banner {{
            position: fixed; left: 0; right: 0; bottom: 0; z-index: 999999;
            background: #fff4c2; border-top: 3px solid #e0a800; color: #222;
            padding: 12px 28px; font-size: 21px; line-height: 1.35; font-family: sans-serif;
            box-shadow: 0 -4px 12px rgba(0,0,0,0.15);
          }}
          .demo-banner b {{ color: #8a5a00; }}
          section.main .block-container, [data-testid="stMainBlockContainer"] {{ padding-bottom: 140px; }}
        </style>
        <div class="demo-banner"><b>🎬 Demo mode</b> · {html.escape(text)}</div>
        """,
        unsafe_allow_html=True,
    )
