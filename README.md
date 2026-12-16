# RAG Patterns

**Watch eleven Retrieval-Augmented Generation techniques work on the same documents, see exactly what each
one retrieves, and compare the results.**

Every technique answers questions about the same fictional farmers' cooperative, *GreenFields Co-op*
(49 documents: crop guides, pest notes, equipment manuals, policies, board minutes, a price list and a
6,000-word handbook). Every technique implements one interface, so the CLI, the Streamlit app and the
evaluation treat them all the same, and every intermediate step (rankings, rewritten queries, relevance
grades, the knowledge-graph subgraph, the agent's tool calls) is recorded in a trace you can inspect.

> **Status:** all eleven techniques run end to end against the Claude API (`claude-haiku-5-5`). The 90
> offline tests and 17 live tests pass, the full evaluation is in [eval/results.md](eval/results.md), and every
> technique has a demo video with real answers.

## Quick start

```bash
make setup                      # uv sync: Python 3.11+, local embedding + reranking models
cp .env.example .env            # then put your ANTHROPIC_API_KEY in .env
make test                       # offline tests (live LLM tests skip without a key)
make app                        # Streamlit app at http://localhost:8501
```

```bash
uv run rag-patterns list
uv run rag-patterns ask hybrid "What does error code E-47 mean on the sprayer?" --trace
uv run python -m rag_patterns.techniques.graph_rag "Who owns the farm where the Copperfield barley trial will take place?"
```

Other targets: `make test-llm` (live end-to-end tests), `make eval` (writes [eval/results.md](eval/results.md)),
`make eval-retrieval` (retrieval metrics only, no LLM calls), `make demos` (records the videos),
`make demos-raw` (the same demos without the caption banner, at 1080p with `.srt` subtitles, for video
editing: see [demos/raw/](demos/raw/README.md)).

Defaults: answers by `claude-haiku-5-5` (effort `low`); judge `claude-sonnet-5-5`; embeddings
`BAAI/bge-small-en-v1.5`; reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`; LanceDB; `rank_bm25`; networkx.
Change models in `.env`. Every LLM response is cached in `.cache/llm/`, so re-runs are free.

## The app

Pick a technique, ask a question, and see the answer and the retrieved chunks (with scores) side by side. Open
**🔍 Retrieved chunks & trace** for every intermediate step. The *Compare techniques* tab runs several
techniques on one question. Turn on *Demo mode* for the caption banner used in the videos.

## The techniques

Every technique uses the same chunks (800 characters, 100 overlap) unless changing them *is* the technique,
the same answer prompt (answer only from the passages, cite `[chunk-id]`, say "I couldn't find that…"
otherwise), and the same top 5. Techniques 3, 4, 5, 8 and 9 start from plain vector search, so their
results show the effect of the technique itself compared with naive RAG.

**Eval** lines come from [eval/results.md](eval/results.md): hit rate / MRR / source recall over 27
answerable questions, the LLM judge's correctness (1–5), and the estimated cost per question. Each question
was answered and judged once, so differences in correctness under about 0.2 are noise (see the
commentary in the results).

### 1. Naive RAG · [`naive.py`](src/rag_patterns/techniques/naive.py) · 🎬 [video](demos/01-naive-rag.mp4)

**What:** chunk the documents, embed each chunk, embed the question, give the 5 most similar chunks to the LLM.
**When:** the baseline. Often good enough when questions use the documents' own words.
**Trade-offs:** fast and cheap. It misses facts that sit in a second document (multi-hop), and its top 5
often come from one document. In the video, all five chunks come from the pivot manual, but not the one
with the ALARM 3 steps, and the staff directory with the name and extension never appears, so the answer
cannot say whom to call.
**Eval:** 100% / 0.78 / 88% · correctness 3.67 · US$0.00034 per question.

### 2. Hybrid search (BM25 + vector, RRF) · [`hybrid.py`](src/rag_patterns/techniques/hybrid.py) · 🎬 [video](demos/02-hybrid-search.mp4)

**What:** run BM25 keyword search and vector search, then merge the two rankings with reciprocal rank fusion
(each chunk scores 1/(60 + rank) per list).
**When:** exact codes, names and numbers matter (error codes, item codes, people).
**Trade-offs:** cheap, no LLM. RRF rewards agreement, so weak keyword matches on common words can push out
strong vector results. On this corpus it scored *below* naive RAG, with 7 false refusals against 5.
**Eval:** 93% / 0.80 / 81% · correctness 3.57 · US$0.00034.

### 3. Reranking · [`rerank.py`](src/rag_patterns/techniques/rerank.py) · 🎬 [video](demos/03-reranking.mp4)

**What:** vector search for 20 candidates, then a cross-encoder reads question and chunk *together*, scores
all 20, and keeps the best 5.
**When:** you want better precision at a small, local cost. A very common first upgrade.
**Trade-offs:** about 0.4 s of CPU per question here. It can only reorder what the first stage found, and a
general-purpose reranker can make things worse: in the video it pushes the F-12 procedure steps out. It puts
the right document first more often (MRR 0.88 vs 0.78), but the answers are no better: the LLM reads all
five chunks, so their order inside the top 5 matters little.
**Eval:** 100% / 0.88 / 89% · correctness 3.63 · US$0.00034.

### 4. Query rewriting + HyDE · [`hyde.py`](src/rag_patterns/techniques/hyde.py) · 🎬 [video](demos/04-query-rewriting-hyde.mp4)

**What:** one LLM call rewrites the question as a precise search query *and* writes a hypothetical answer
passage (HyDE). We search with the original, the rewrite and the hypothetical passage, then fuse the three
rankings.
**When:** users ask in casual or vague language that does not match the documents' vocabulary.
**Trade-offs:** an extra LLM call per question. The hypothetical passage invents facts; it is only used for
searching, but it can steer retrieval wrong. In the video it invents an age limit of 35 for the young-farmer
discount (the real limit is under 30), and the fee-waiver chunk drops out of the top 5. On this corpus it
was weakest on exactly the vague questions it is meant for (recall 62% vs 88% for naive RAG).
**Eval:** 96% / 0.77 / 83% · correctness 3.60 · US$0.00050.

### 5. Multi-query / RAG-Fusion · [`multi_query.py`](src/rag_patterns/techniques/multi_query.py) · 🎬 [video](demos/05-multi-query-rag-fusion.mp4)

**What:** the LLM writes 4 search queries (one per part of a multi-part question, plus rephrasings); each
runs its own vector search, together with the original question, and RRF merges them.
**When:** questions with several parts, or questions that can be phrased many ways.
**Trade-offs:** an extra LLM call and several searches. RRF rewards consensus: a chunk found by only one
query (even at rank 1) scores 1/61, less than any chunk two queries both rank in their top 60 (pinned by an
offline test). In the video, one query finds the combine's price at rank 2 and RRF drops it. Results also
vary from run to run: on the ALARM 3 question, the rewrites reached the staff directory in 4 of 9 fresh
runs. Only 1 false refusal in the eval.
**Eval:** 100% / 0.77 / 87% · correctness 3.90 · US$0.00042.

### 6. Parent-document (small-to-big) · [`parent_document.py`](src/rag_patterns/techniques/parent_document.py) · 🎬 [video](demos/06-parent-document.mp4)

**What:** search small 300-character chunks for precise matches, then give the LLM the whole section (up to
3,000 characters) each one came from.
**When:** answers span several sentences or a whole list: procedures, tables, step-by-step rules.
**Trade-offs:** about 1.8× more text per question. Tiny chunks match passing mentions, so the section
returned is often the wrong part of the right document (the cold-store policy's introduction instead of its
table of rooms); document-level metrics count that as a hit, which flatters it. Lowest correctness on
lookups (3.1). In the video it returns all four TL-2 wash-down steps where naive RAG gets only the paragraph
after them, and misses the AGM minutes that naive RAG finds.
**Eval:** 96% / 0.70 / 83% · correctness 3.43 · US$0.00044.

### 7. Contextual retrieval · [`contextual.py`](src/rag_patterns/techniques/contextual.py) · 🎬 [video](demos/07-contextual-retrieval.mp4)

**What:** at indexing time, for every chunk, the LLM reads the whole document and writes one or two sentences
that situate the chunk ("This chunk is from the Zone B irrigation schedule…"). That context is embedded with
the chunk. Querying is plain vector search. The document is sent as a cached prompt prefix, so it is billed
cheaply after the first chunk.
**When:** chunks depend on context they do not repeat (zone names, product names in titles, "the above").
**Trade-offs:** one LLM call per chunk (372 here, about US$0.07) whenever you re-index; queries cost the same
as naive RAG. The added context is LLM-written; the answer step still reads only the original chunk text.
In the video the furrow-irrigation chunk of the gate S2 block rises from 18th to 3rd once its context names
the zone; it does not help when the answer needs a second document. The best value in the eval.
**Eval:** 100% / 0.88 / 88% · correctness 3.93 · US$0.00031, plus US$0.068 once to index.

### 8. Corrective RAG · [`corrective.py`](src/rag_patterns/techniques/corrective.py) · 🎬 [video](demos/08-corrective-rag.mp4)

**What:** retrieve 5, have the LLM grade each chunk relevant or not, answer only from relevant chunks. If none
pass, rewrite the query and retry with hybrid search; if nothing passes again, answer "not found" without
calling the answer step.
**When:** wrong or made-up answers are costly, and many questions fall outside the documents.
**Trade-offs:** one to three extra LLM calls. Grading can only remove chunks, and the retry runs only when
nothing passes: for the AGM summary in the video, 1 chunk of 5 passes, so the AGM's resolutions never reach
the answer. The strict grader gave 7 false refusals in the eval (naive RAG: 5). Its MRR is computed over the
chunks left after grading (2.1 on average), so it is not comparable with the others.
**Eval:** 96% / 0.93 / 85% · correctness 3.53 · US$0.00067.

### 9. Self-RAG answer check · [`self_rag.py`](src/rag_patterns/techniques/self_rag.py) · 🎬 [video](demos/09-self-rag.mp4)

**What:** answer with citations, check that every cited id was retrieved (no LLM), have the LLM check every
claim against the chunks it cites, and rewrite the answer once with the reviewer's feedback if anything is
unsupported.
**When:** you must show that each statement is backed by a source.
**Trade-offs:** up to three extra LLM calls. It verifies what was retrieved; it cannot add facts retrieval
missed. In the video it catches a claim its cited chunk does not support and rewrites the answer, but keeps
a fully supported answer to the ALARM 3 question that cannot say whom to call. In the eval it rewrote 5
answers and scored the same as naive RAG at 2.8× the cost.
**Eval:** 100% / 0.78 / 88% (same retrieval as naive RAG by design) · correctness 3.63 · US$0.00094.

### 10. GraphRAG · [`graph_rag.py`](src/rag_patterns/techniques/graph_rag.py) · 🎬 [video](demos/10-graph-rag.mp4)

**What:** at indexing time the LLM extracts entities and relations from every section into a networkx graph.
Entities with the same name merge, which links documents. At query time: find the question's entities by name
or embedding (no LLM), expand two hops, and let one LLM call pick the subgraph's facts that answer the question,
step by step. The sections those facts came from take turns with vector-search sections to fill the context,
and the picked facts are added as an extra passage. The trace draws the subgraph and lists the picked facts.
**When:** multi-hop questions about connected entities (people → farms → trials → zones).
**Trade-offs:** one LLM call per section to index (342 here, US$0.15), plus one per question. Extraction is
lossy: the directory's "Farm" column became the relation "Joseph Mbeki *farms* Cedar Hollow Farm", the same
thing can end up as two nodes ("Field Portal" and "GreenFields Field Portal"), and numbers in tables are
often lost. In the video it chains Copperfield → Plot 7 → Cedar Hollow Farm ← Joseph Mbeki across two
documents, but fails a lookup that naive RAG answers (the Kestrel apple temperature), because no extracted
fact holds the number. Multi-hop recall 86% (naive RAG: 69%); lookups 3.6 (naive RAG: 4.3).
**Eval:** 100% / 0.74 / 90% · correctness 3.97 · US$0.00088, plus US$0.150 once to index.

### 11. Agentic RAG · [`agentic.py`](src/rag_patterns/techniques/agentic.py) · 🎬 [video](demos/11-agentic-rag.mp4)

**What:** an LLM agent gets the retrievers as tools: `search_documents` (vector, keyword or hybrid + rerank),
`read_section` and `graph_lookup`. It decides step by step what to call, reads the results and searches again
or answers, within a budget of 6 tool calls.
**When:** hard, open-ended or multi-hop questions where a fixed recipe falls short.
**Trade-offs:** the slowest and most expensive technique (2 to 6 LLM calls per question, 3.6× naive RAG's
cost), and the least predictable: the same question can take different paths. The clear winner in the eval
(multi-hop correctness 4.6 vs 3.1 for naive RAG). In the video it searches again for the missing half of a
two-part question, but on the ALARM 3 question it stops at the role and never looks up the name.
**Eval:** 100% / 0.96 / 94% · correctness 4.47 · US$0.00120 (its `graph_lookup` tool uses the GraphRAG index).

## Evaluation

`make eval` runs every technique on [30 questions](eval/questions.jsonl): 7 lookup, 5 keyword, 7 multi-hop,
4 vague, 4 summary and 3 that the documents cannot answer. It writes [eval/results.md](eval/results.md):

- **Hit rate@k, MRR and source recall@k**, computed from the source document ids of each question.
- **Correctness 1–5** from an LLM judge against the reference answers (prompt: [eval/judge_prompt.md](eval/judge_prompt.md)).
- **Correct refusals** on the 3 unanswerable questions, and false refusals on the others.
- **Latency, tokens and estimated cost** per question, plus the one-off **index cost** (contextual, GraphRAG).
- **"What the numbers show"**, an honest reading of the table ([eval/commentary.md](eval/commentary.md)).

Per-question details go to `eval/runs/<technique>.jsonl`. LLM responses are cached on disk, keyed by a
hash of the request, so a re-run costs nothing; `RAG_LLM_CACHE=0` turns the cache off for fresh samples.
The full run in `eval/results.md` cost about US$1.61, estimated from token counts and list prices: the
Sonnet judge US$1.20, the 330 answers US$0.19, and the contextual and GraphRAG indexes US$0.22 once.
`JUDGE_MODEL=claude-haiku-5-5` cuts the judge's cost about 20×; it has not been compared with the Sonnet
judge here.

## Repository layout

```
data/                       the GreenFields Co-op corpus (48 Markdown files + pricing-2026.csv)
docs/dataset-design.md      the "world bible": planted facts, cross-references, absent topics
src/rag_patterns/core/      types, loader, chunking, embeddings, LanceDB store, BM25, RRF, reranker, LLM client
src/rag_patterns/techniques one module per technique (each starts with a learner docstring; each has a CLI)
src/rag_patterns/app/       Streamlit app, trace rendering, demo questions and captions
eval/                       questions, judge prompt, runner, results
demos/                      videos + Playwright recording scripts (demos/scripts/)
demos/raw/                  caption-free 1080p takes with .srt subtitles and timings, for video editing
tests/                      offline tests + live tests (pytest -m llm)
```

## How the tests are honest

- **Offline tests** use the real corpus and the real embedding and reranking models. They pin the claims made
  in this README and in the videos: for example, that the reranker drops the F-12 steps, and that
  parent-document returns all four TL-2 steps.
- **LLM-driven control flow** (CRAG's retry, Self-RAG's rewrite, the agent's tool loop and budget, GraphRAG's
  two hops) is tested with a scripted stand-in for the LLM. These tests check the logic, not answer quality.
- **Live tests** (`make test-llm`) run every technique end to end against the Claude API. They skip without a
  key, and no technique counts as done until its live test has passed. Responses are
  cached, so each live case was also run 4 times with the cache off: a case that passed only from the cache
  would prove nothing (one did, and was replaced).
- **Determinism:** the same question must send the same prompts in every process, or cached results and
  recordings stop matching. A test runs GraphRAG's fact listing under three hash seeds.

## License

MIT licensed. GreenFields Co-op, its people and its places are fictional.
