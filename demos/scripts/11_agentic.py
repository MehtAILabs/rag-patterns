"""Record demos/11-agentic-rag.mp4: opens the app, selects 'agentic', asks the two prepared
questions from rag_patterns.app.demo_script.DEMOS and walks through the trace panel.

Run:  uv run python demos/scripts/11_agentic.py
"""

from _record import main

if __name__ == "__main__":
    main("agentic", "11-agentic-rag")
