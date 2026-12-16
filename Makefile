# RAG Patterns — common commands. Run `make help` for the list.
.PHONY: help setup test test-llm eval eval-retrieval app demos demos-raw clean

PY := uv run

help:
	@echo "make setup           install dependencies with uv"
	@echo "make test            run the test suite (LLM tests skip without ANTHROPIC_API_KEY)"
	@echo "make test-llm        run only the live end-to-end tests against the Claude API"
	@echo "make eval            run every technique on eval/questions.jsonl, write eval/results.md"
	@echo "make eval-retrieval  same, but retrieval metrics only (no LLM calls)"
	@echo "make app             start the Streamlit app on http://localhost:8501"
	@echo "make demos           record the demo videos into demos/*.mp4"
	@echo "make demos-raw       record caption-free 1080p takes + .srt subtitles into demos/raw/"
	@echo "make clean           delete local caches (.cache/)"

setup:
	uv sync

test:
	$(PY) pytest

test-llm:
	$(PY) pytest -m llm

eval:
	$(PY) python eval/run_eval.py

eval-retrieval:
	$(PY) python eval/run_eval.py --retrieval-only

app:
	$(PY) streamlit run src/rag_patterns/app/streamlit_app.py

demos:
	@for f in demos/scripts/[0-9]*.py; do $(PY) python $$f || echo "  ($$f did not record; see message above)"; done

demos-raw:
	@for f in demos/scripts/[0-9]*.py; do $(PY) python $$f --raw || echo "  ($$f did not record; see message above)"; done
	@$(PY) python demos/scripts/raw_index.py

clean:
	rm -rf .cache
