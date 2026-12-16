"""`rag-patterns` command line.

    rag-patterns list                              # show all techniques
    rag-patterns ask naive "How deep do I drill winter wheat?" [--trace] [--json]
    rag-patterns index graph_rag                   # build (and cache) an index ahead of time

Each technique module is also runnable on its own, e.g.
    python -m rag_patterns.techniques.hybrid "What does error E-47 mean?"
"""

from __future__ import annotations

import argparse
import json
import sys

from rag_patterns.config import get_settings
from rag_patterns.core.loader import load_corpus
from rag_patterns.techniques import TECHNIQUES, get_technique
from rag_patterns.techniques.base import print_result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-patterns", description="Run RAG techniques on the GreenFields corpus.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the techniques")
    ask = sub.add_parser("ask", help="ask one technique a question")
    ask.add_argument("technique", choices=list(TECHNIQUES))
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=None)
    ask.add_argument("--trace", action="store_true", help="print intermediate steps")
    ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    idx = sub.add_parser("index", help="build a technique's index (cached for later runs)")
    idx.add_argument("technique", choices=list(TECHNIQUES))
    args = parser.parse_args(argv)

    if args.command == "list":
        for key, cls in TECHNIQUES.items():
            needs = [w for w, flag in (("index", cls.needs_llm_to_index), ("retrieve", cls.needs_llm_to_retrieve)) if flag]
            llm = f" (needs the LLM to {' and '.join(needs)})" if needs else ""
            print(f"{cls.number:>2}. {key:<16} {cls.title}{llm}\n    {cls.summary}")
        return 0

    docs = load_corpus(get_settings().data_dir)
    pipeline = get_technique(args.technique)(top_k=getattr(args, "top_k", None))
    pipeline.index(docs)
    if args.command == "index":
        u = pipeline.index_usage
        print(f"Indexed {len(docs)} documents in {pipeline.index_seconds:.1f}s; LLM calls {u.llm_calls}, est. cost ${u.cost_usd:.4f}")
        return 0

    result = pipeline.query(args.question)
    if args.json:
        json.dump(result.to_dict(), sys.stdout, indent=2, default=str)
        print()
    else:
        print_result(result, show_trace=args.trace)
    return 0 if result.error is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
