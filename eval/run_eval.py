"""Run every technique on eval/questions.jsonl and write eval/results.md.

    uv run python eval/run_eval.py                       # all techniques, full eval
    uv run python eval/run_eval.py --techniques naive hybrid
    uv run python eval/run_eval.py --retrieval-only      # no LLM calls at all
    uv run python eval/run_eval.py --limit 5             # quick smoke run

Metrics per technique:
- Hit rate@k: share of answerable questions where at least one final-context chunk comes
  from one of the question's source documents.
- MRR: mean of 1/rank of the first such chunk (0 if none).
- Source recall@k: share of a question's source documents that appear in the final context,
  averaged. Stricter than hit rate for multi-hop and summary questions that need 2–4 documents.
- Correctness: LLM-as-judge score 1–5 against the reference answer (prompt: eval/judge_prompt.md),
  averaged over all 30 questions (unanswerable questions score 5 for a clean refusal).
- Correct refusals: unanswerable questions the technique declined to answer (judge's is_refusal).
- False refusals: answerable questions it declined to answer.
- Latency, tokens and estimated cost per query (LLM response cache hits count at their
  original API latency and full token cost, so numbers do not depend on the cache).
- Index cost: one-off LLM cost of building the index (contextual retrieval, GraphRAG).

Per-question details go to eval/runs/<technique>.jsonl.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from rag_patterns.config import get_settings  # noqa: E402
from rag_patterns.core.llm import LLMClient, LLMOutputError, LLMUnavailableError  # noqa: E402
from rag_patterns.core.loader import load_corpus  # noqa: E402
from rag_patterns.techniques import TECHNIQUES  # noqa: E402
from rag_patterns.techniques.base import BasePipeline, QueryContext  # noqa: E402

EVAL_DIR = REPO / "eval"
QUESTION_TYPES = ["lookup", "keyword", "multi-hop", "vague", "summary", "unanswerable"]

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        # Reasoning first, so the score follows from it.
        "reasoning": {"type": "string"},
        "is_refusal": {"type": "boolean"},
        "score": {"type": "integer"},
    },
    "required": ["reasoning", "is_refusal", "score"],
    "additionalProperties": False,
}


def load_questions(path: Path = EVAL_DIR / "questions.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_metrics(chunk_doc_ids: list[str], sources: list[str]) -> tuple[bool, float, float]:
    """(hit, reciprocal rank, source recall) using chunk ranks in the final context."""
    recall = len(set(sources) & set(chunk_doc_ids)) / len(sources) if sources else 0.0
    for rank, doc_id in enumerate(chunk_doc_ids, start=1):
        if doc_id in sources:
            return True, 1.0 / rank, recall
    return False, 0.0, recall


class Judge:
    def __init__(self) -> None:
        settings = get_settings()
        self.llm = LLMClient(model=settings.judge_model, effort="low")
        self.template = (EVAL_DIR / "judge_prompt.md").read_text(encoding="utf-8")

    def __call__(self, q: dict, answer: str) -> dict:
        prompt = (
            self.template.replace("{question}", q["question"])
            .replace("{reference}", q["reference_answer"])
            .replace("{answer}", answer)
            .replace("{answerable_text}", "ANSWERABLE" if q["answerable"] else "UNANSWERABLE")
        )
        data, response = self.llm.complete_json(prompt, JUDGE_SCHEMA, max_tokens=2048)
        score = max(1, min(5, int(data["score"])))
        return {
            "score": score,
            "is_refusal": bool(data["is_refusal"]),
            "reasoning": data.get("reasoning", ""),
            "judge_cost_usd": response.usage.cost_usd,
        }


def run_one(pipeline: BasePipeline, q: dict, judge: Judge | None, retrieval_only: bool) -> dict:
    record: dict = {"id": q["id"], "type": q["type"], "question": q["question"], "answerable": q["answerable"]}
    if retrieval_only:
        ctx = QueryContext()
        start = time.perf_counter()
        chunks = pipeline.retrieve(q["question"], ctx)
        record.update(answer=None, error=None, latency_s=time.perf_counter() - start, tokens=0, cost_usd=0.0, llm_calls=0)
    else:
        result = pipeline.query(q["question"])
        chunks = result.chunks
        record.update(
            answer=result.answer,
            error=result.error,
            latency_s=result.latency_s,
            tokens=result.usage.total_tokens,
            cost_usd=result.usage.cost_usd,
            llm_calls=result.usage.llm_calls,
        )
    record["retrieved"] = [sc.chunk.id for sc in chunks]
    if q["answerable"]:
        record["hit"], record["rr"], record["recall"] = retrieval_metrics([sc.chunk.doc_id for sc in chunks], q["source_doc_ids"])
    if judge is not None and record.get("answer"):
        try:
            record["judge"] = judge(q, record["answer"])
        except (LLMUnavailableError, LLMOutputError) as exc:
            record["judge_error"] = str(exc)
    return record


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def summarise(key: str, records: list[dict], pipeline: BasePipeline | None, status: str) -> dict:
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    judged = [r for r in records if "judge" in r]
    summary = {
        "technique": key,
        "number": TECHNIQUES[key].number,
        "title": TECHNIQUES[key].title,
        "status": status,
        "n": len(records),
        "hit_rate": mean([1.0 if r.get("hit") else 0.0 for r in answerable if "hit" in r]),
        "mrr": mean([r["rr"] for r in answerable if "rr" in r]),
        "recall": mean([r["recall"] for r in answerable if "recall" in r]),
        "correctness": mean([r["judge"]["score"] for r in judged]) if len(judged) == len(records) and records else None,
        "judged": len(judged),
        "correct_refusals": sum(1 for r in unanswerable if r.get("judge", {}).get("is_refusal")),
        "false_refusals": sum(1 for r in answerable if r.get("judge", {}).get("is_refusal")),
        "n_unanswerable": len(unanswerable),
        "latency_s": mean([r["latency_s"] for r in records if r.get("latency_s") is not None]),
        "tokens": mean([r["tokens"] for r in records if "tokens" in r]),
        "cost_usd": mean([r["cost_usd"] for r in records if "cost_usd" in r]),
        "index_cost_usd": pipeline.index_usage.cost_usd if pipeline else None,
        "errors": sum(1 for r in records if r.get("error")),
        "by_type": {},
    }
    for t in QUESTION_TYPES:
        rs = [r for r in records if r["type"] == t]
        if not rs:
            continue
        hits = [r["recall"] for r in rs if "recall" in r]
        scores = [r["judge"]["score"] for r in rs if "judge" in r]
        summary["by_type"][t] = {
            "recall": mean(hits),
            "correctness": mean(scores) if len(scores) == len(rs) else None,
        }
    return summary


def evaluate(key: str, docs, questions, judge, retrieval_only: bool, workers: int) -> dict:
    cls = TECHNIQUES[key]
    settings = get_settings()
    if retrieval_only and (cls.needs_llm_to_retrieve or cls.needs_llm_to_index):
        return summarise(key, [], None, "skipped: retrieval needs the LLM")
    if not settings.has_api_key and cls.needs_llm_to_retrieve and not retrieval_only:
        # Without a key every query would fail before retrieval finishes; report it, don't score it as 0%.
        if not any((settings.cache_dir / "llm").rglob("*.json")):
            return summarise(key, [], None, "blocked: needs ANTHROPIC_API_KEY to retrieve")
    pipeline = cls()
    try:
        pipeline.index(docs)
    except LLMUnavailableError:
        return summarise(key, [], None, "blocked: needs ANTHROPIC_API_KEY to build its index")
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(lambda q: run_one(pipeline, q, judge, retrieval_only), questions))
    except LLMUnavailableError:
        return summarise(key, [], pipeline, "blocked: needs ANTHROPIC_API_KEY to retrieve")
    if any((r.get("error") or "").startswith("LLM unavailable") for r in records) and cls.needs_llm_to_retrieve:
        return summarise(key, [], pipeline, "blocked: needs ANTHROPIC_API_KEY to retrieve")
    runs = EVAL_DIR / "runs"
    runs.mkdir(exist_ok=True)
    with (runs / f"{key}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if retrieval_only:
        status = "retrieval only"
    elif any(r.get("error") for r in records):
        status = "partial: " + next(r["error"] for r in records if r.get("error")).split(":")[0]
    elif judge is None or any("judge" not in r for r in records):
        status = "no judge scores"
    else:
        status = "complete"
    if not settings.has_api_key and not retrieval_only and status.startswith("partial"):
        status = "retrieval only (no API key)"
    if key == "self_rag" and status.startswith("retrieval only"):
        status += "; retrieval = naive RAG"
    return summarise(key, records, pipeline, status)


# ----------------------------------------------------------------------------- report


def fmt(value, pattern: str = "{:.2f}", empty: str = "—") -> str:
    return empty if value is None else pattern.format(value)


def write_report(summaries: list[dict], args, questions: list[dict], elapsed: float) -> str:
    settings = get_settings()
    n_ans = sum(1 for q in questions if q["answerable"])
    lines = [
        "# Evaluation results",
        "",
        f"Generated by `make eval` on {dt.date.today().isoformat()} in {elapsed / 60:.1f} min. "
        f"Questions: {len(questions)} ({n_ans} answerable, {len(questions) - n_ans} not answerable from the documents). "
        f"Generation model: `{settings.llm_model}` (effort `{settings.llm_effort}`). Judge: `{settings.judge_model}`. "
        f"Chunks given to the LLM: top {settings.top_k}." + (" **Retrieval-only run: no LLM calls.**" if args.retrieval_only else "")
        + (
            ""
            if settings.has_api_key or args.retrieval_only
            else " **No ANTHROPIC_API_KEY was set for this run: answers, judge scores, tokens and costs could not be "
            "computed, and techniques that need the LLM to index or retrieve are blocked.**"
        ),
        "",
        "| # | Technique | Hit rate@k | MRR | Source recall@k | Correctness (1–5) | Correct refusals | False refusals | Avg latency (s) | Avg tokens / query | Est. cost / query | Index cost | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        refusals = f"{s['correct_refusals']}/{s['n_unanswerable']}" if s["judged"] else "—"
        false_ref = str(s["false_refusals"]) if s["judged"] else "—"
        lines.append(
            f"| {s['number']} | {s['title']} | {fmt(s['hit_rate'], '{:.0%}')} | {fmt(s['mrr'])} | {fmt(s['recall'], '{:.0%}')} | {fmt(s['correctness'])} | "
            f"{refusals} | {false_ref} | {fmt(s['latency_s'])} | {fmt(s['tokens'], '{:,.0f}')} | "
            f"{fmt(s['cost_usd'], '${:.5f}')} | {fmt(s['index_cost_usd'], '${:.3f}')} | {s['status']} |"
        )
    lines += [
        "",
        "Hit rate, MRR and source recall use the source document IDs in `eval/questions.jsonl` and are computed over the answerable "
        "questions only. Latency is wall time per question with the LLM's API time in place of cache reads, measured "
        f"with {args.workers} questions running in parallel (CPU-bound steps such as the cross-encoder slow down under "
        "parallel load; use `--workers 1` for single-question latency). Costs are estimates from token "
        "counts and list prices (see `src/rag_patterns/core/llm.py`); local embedding and reranking models cost nothing.",
        "",
        "## By question type",
        "",
        "Source recall@k / correctness for each question type. (Recall rather than hit rate, because "
        "hit rate is close to 100% for most techniques and hides the differences on multi-document questions.)",
        "",
        "| Technique | " + " | ".join(QUESTION_TYPES) + " |",
        "|---|" + "---|" * len(QUESTION_TYPES),
    ]
    for s in summaries:
        cells = []
        for t in QUESTION_TYPES:
            bt = s["by_type"].get(t)
            if not bt:
                cells.append("—")
            elif t == "unanswerable":
                cells.append(f"– / {fmt(bt['correctness'], '{:.1f}')}")
            else:
                cells.append(f"{fmt(bt['recall'], '{:.0%}')} / {fmt(bt['correctness'], '{:.1f}')}")
        lines.append(f"| {s['number']}. {s['technique']} | " + " | ".join(cells) + " |")
    commentary = EVAL_DIR / "commentary.md"
    lines += ["", "## What the numbers show", ""]
    lines.append(commentary.read_text(encoding="utf-8").strip() if commentary.exists() else "_No commentary yet._")
    report = "\n".join(lines) + "\n"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--techniques", nargs="*", default=list(TECHNIQUES), choices=list(TECHNIQUES))
    parser.add_argument("--retrieval-only", action="store_true", help="skip generation and judging")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--workers", type=int, default=4, help="questions answered in parallel")
    parser.add_argument("--output", default=str(EVAL_DIR / "results.md"))
    args = parser.parse_args()

    settings = get_settings()
    questions = load_questions()[: args.limit]
    docs = load_corpus(settings.data_dir)
    judge = None if args.retrieval_only or not settings.has_api_key else Judge()
    if not settings.has_api_key and not args.retrieval_only:
        print("ANTHROPIC_API_KEY is not set: answers and judge scores will be missing; retrieval metrics are still computed.")

    start = time.perf_counter()
    summaries = []
    for key in args.techniques:
        t0 = time.perf_counter()
        print(f"[{TECHNIQUES[key].number:02d}] {key} …", flush=True)
        s = evaluate(key, docs, questions, judge, args.retrieval_only, args.workers)
        summaries.append(s)
        print(
            f"     {s['status']}: hit {fmt(s['hit_rate'], '{:.0%}')}, MRR {fmt(s['mrr'])}, recall {fmt(s['recall'], '{:.0%}')}, "
            f"correctness {fmt(s['correctness'])}, {time.perf_counter() - t0:.0f}s",
            flush=True,
        )
    report = write_report(summaries, args, questions, time.perf_counter() - start)
    Path(args.output).write_text(report, encoding="utf-8")
    (EVAL_DIR / "results.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Wrote {Path(args.output).relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
