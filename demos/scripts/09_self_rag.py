"""Record demos/09-self-rag.mp4: opens the app, selects 'self_rag', asks the two prepared
questions from rag_patterns.app.demo_script.DEMOS and walks through the trace panel.

Run:  uv run python demos/scripts/09_self_rag.py
"""

from _record import main

if __name__ == "__main__":
    main("self_rag", "09-self-rag")
