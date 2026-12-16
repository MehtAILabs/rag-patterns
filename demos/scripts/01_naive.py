"""Record demos/01-naive-rag.mp4: opens the app, selects 'naive', asks the two prepared
questions from rag_patterns.app.demo_script.DEMOS and walks through the trace panel.

Run:  uv run python demos/scripts/01_naive.py
"""

from _record import main

if __name__ == "__main__":
    main("naive", "01-naive-rag")
