# Raw demo takes (for video editing)

The same demos as the videos in [`demos/`](..), recorded for editing instead of watching:

- **No caption banner.** The captions are in an `.srt` subtitle file next to each take, timed to when the
  banner would have shown them: the intro from the start, then each question's caption from the moment
  its answer appears until the next answer. Most video editors import `.srt` as a caption track you can
  restyle, retime, translate or drop. Long captions are split into sentence-sized cues.
- **1920x1080, 25 fps, H.264, standard (limited) color range.** The page has the same 1280x720 layout
  as the captioned videos, drawn at 1.5x, so text stays sharp at 1080p.
- **A `.json` file per take** with the questions, the caption text and timings, and the times of each
  step (also in the tables below).

These are separate recordings, not the captioned videos with the banner removed, so their timing
differs slightly. Takes 1 and 3–8 also scroll further through the trace than their captioned videos,
which were recorded before a recorder fix. All answers come from the same cached
LLM responses as the captioned videos.

Re-record with `make demos-raw` (needs the LLM cache or an API key, like `make demos`).

Times are in seconds from the start of the take. They come from the recorder's clock, which starts a
moment before the video does, so subtitle cues and the times below land up to about half a second
after the moment on screen. Shift the subtitle track in your editor if you need it exact.

## 01 · Naive RAG

[`01-naive-rag.mp4`](01-naive-rag.mp4) · 61.4 s · 6.8 MB · subtitles [`01-naive-rag.srt`](01-naive-rag.srt) · timings [`01-naive-rag.json`](01-naive-rag.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. How deep should GF Amberline winter wheat be drilled? | 4.9 | 8.2 | 21.2 | 29.8 |
| 2. Who should I call if a pivot irrigating Zone A stops with ALARM 3? | 32.3 | 36.2 | 49.0 | 57.6 |

## 02 · Hybrid search (BM25 + vector, RRF)

[`02-hybrid-search.mp4`](02-hybrid-search.mp4) · 61.9 s · 8.5 MB · subtitles [`02-hybrid-search.srt`](02-hybrid-search.srt) · timings [`02-hybrid-search.json`](02-hybrid-search.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. What should an operator do when the HT-450 shows code F-12? | 4.9 | 8.4 | 21.7 | 31.3 |
| 2. Can young farmers get a discount? | 33.7 | 36.2 | 49.0 | 58.2 |

## 03 · Reranking (retrieve 20 → cross-encoder → top 5)

[`03-reranking.mp4`](03-reranking.mp4) · 69.4 s · 9.2 MB · subtitles [`03-reranking.srt`](03-reranking.srt) · timings [`03-reranking.json`](03-reranking.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. What is the re-entry interval after a field has been sprayed with mancozeb? | 4.9 | 10.6 | 24.1 | 34.6 |
| 2. What should an operator do when the HT-450 shows code F-12? | 37.0 | 42.1 | 54.9 | 65.7 |

## 04 · Query rewriting + HyDE

[`04-query-rewriting-hyde.mp4`](04-query-rewriting-hyde.mp4) · 66.6 s · 8.6 MB · subtitles [`04-query-rewriting-hyde.srt`](04-query-rewriting-hyde.srt) · timings [`04-query-rewriting-hyde.json`](04-query-rewriting-hyde.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. After the July 2026 blight outbreak, what did the potato harvester have to go through before leaving Zone B, and what does that involve? | 4.9 | 11.8 | 24.9 | 35.3 |
| 2. Can young farmers get a discount? | 37.7 | 40.3 | 53.0 | 62.7 |

## 05 · Multi-query / RAG-Fusion

[`05-multi-query-rag-fusion.mp4`](05-multi-query-rag-fusion.mp4) · 67.8 s · 8.1 MB · subtitles [`05-multi-query-rag-fusion.srt`](05-multi-query-rag-fusion.srt) · timings [`05-multi-query-rag-fusion.json`](05-multi-query-rag-fusion.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. Who should I call if a pivot irrigating Zone A stops with ALARM 3? | 4.9 | 8.9 | 22.4 | 32.3 |
| 2. How far in advance can an Associate Member book the Granmaster CX-9 combine, and what does it cost per hectare? | 34.7 | 40.8 | 53.5 | 64.1 |

## 06 · Parent-document (small-to-big)

[`06-parent-document.mp4`](06-parent-document.mp4) · 67.2 s · 9.9 MB · subtitles [`06-parent-document.srt`](06-parent-document.srt) · timings [`06-parent-document.json`](06-parent-document.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. What cleaning steps must the Tuberlift TL-2 go through before leaving a blight-affected field? | 4.9 | 10.0 | 23.3 | 35.1 |
| 2. Summarize the main decisions made at the 2026 AGM. | 37.6 | 40.9 | 53.6 | 63.5 |

## 07 · Contextual retrieval

[`07-contextual-retrieval.mp4`](07-contextual-retrieval.mp4) · 65.9 s · 8.9 MB · subtitles [`07-contextual-retrieval.srt`](07-contextual-retrieval.srt) · timings [`07-contextual-retrieval.json`](07-contextual-retrieval.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. Which zone draws water through gate S2 and on which days? | 4.9 | 8.4 | 21.6 | 33.2 |
| 2. Who owns the farm where the Copperfield barley trial will take place? | 35.6 | 39.6 | 52.3 | 62.2 |

## 08 · Corrective RAG (grade → retry or 'not found')

[`08-corrective-rag.mp4`](08-corrective-rag.mp4) · 57.0 s · 4.6 MB · subtitles [`08-corrective-rag.srt`](08-corrective-rag.srt) · timings [`08-corrective-rag.json`](08-corrective-rag.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. Does GreenFields Co-op offer crop insurance to its members? | 4.9 | 8.5 | 21.1 | 28.5 |
| 2. Summarize the main decisions made at the 2026 AGM. | 30.9 | 34.1 | 46.8 | 53.4 |

## 09 · Self-RAG answer check

[`09-self-rag.mp4`](09-self-rag.mp4) · 67.2 s · 9.0 MB · subtitles [`09-self-rag.srt`](09-self-rag.srt) · timings [`09-self-rag.json`](09-self-rag.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. Give an overview of how GreenFields manages the risk of pests and diseases. | 4.9 | 9.4 | 22.6 | 34.6 |
| 2. Who should I call if a pivot irrigating Zone A stops with ALARM 3? | 37.0 | 40.9 | 53.6 | 63.5 |

## 10 · GraphRAG (knowledge graph + vector)

[`10-graph-rag.mp4`](10-graph-rag.mp4) · 69.7 s · 8.8 MB · subtitles [`10-graph-rag.srt`](10-graph-rag.srt) · timings [`10-graph-rag.json`](10-graph-rag.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. Who owns the farm where the Copperfield barley trial will take place? | 4.9 | 9.1 | 22.7 | 34.8 |
| 2. What temperature is the Kestrel Cold Store kept at for apples? | 37.2 | 41.2 | 53.9 | 66.0 |

## 11 · Agentic RAG (tool-using agent)

[`11-agentic-rag.mp4`](11-agentic-rag.mp4) · 75.6 s · 10.7 MB · subtitles [`11-agentic-rag.srt`](11-agentic-rag.srt) · timings [`11-agentic-rag.json`](11-agentic-rag.json)

| Question | typing starts | answer shown | trace opened | trace closed |
|---|---|---|---|---|
| 1. How far in advance can an Associate Member book the Granmaster CX-9 combine, and what does it cost per hectare? | 4.9 | 14.6 | 27.7 | 38.8 |
| 2. Who should I call if a pivot irrigating Zone A stops with ALARM 3? | 41.3 | 47.1 | 59.9 | 71.8 |
