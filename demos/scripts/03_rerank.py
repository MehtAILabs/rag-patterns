"""Record demos/03-reranking.mp4: opens the app, selects 'rerank', asks the two prepared
questions from rag_patterns.app.demo_script.DEMOS and walks through the trace panel.

Run:  uv run python demos/scripts/03_rerank.py
"""

from _record import main

if __name__ == "__main__":
    main("rerank", "03-reranking")
