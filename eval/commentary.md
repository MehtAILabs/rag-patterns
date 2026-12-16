One sample per question and technique, one judge call per answer, 27 answerable questions. Read the
noise section before comparing two rows.

**What stands out**

- **The agent is the only clear winner: correctness 4.47 vs 3.67 for naive RAG.** The gain is largest
  where naive RAG is weakest: multi-hop 4.6 vs 3.1, summaries 4.0 vs 2.0, vague questions 4.8 vs 3.5. It
  searches again when the first results are not enough (2 LLM calls on 13 questions, 3 on 12, 4 on 3, 6 on
  2). That costs 3.6× naive RAG per question (US$0.0012 vs $0.00034, about 9,700 tokens) and 5.2 s vs
  1.8 s, and its `graph_lookup` tool needs the GraphRAG index (US$0.15 once).
- **Contextual retrieval is the best value: 3.93 at naive RAG's cost per question.** The context sentences
  are written once at indexing time (372 Haiku calls, about US$0.07 for 49 documents); queries cost the same
  as naive RAG. MRR rises from 0.78 to 0.88.
- **GraphRAG (3.97) and multi-query (3.90) score about the same as contextual retrieval**; the three are
  within noise of each other. GraphRAG has the best multi-hop recall after the agent (86% vs 69% for naive)
  but is weaker on plain lookups (3.6 vs 4.3). On the Kestrel apples question it refuses: the extraction
  step never turned the apple storage temperatures into a fact, and the section with the table does not
  reach the context. Graph extraction is lossy. Multi-query's retrieval numbers barely differ from naive's
  (recall 87% vs 88%), and its gains depend on which rewrites it samples: on the ALARM 3 question, 4 of 9
  fresh runs reached the staff directory.
- **Reranking improves the ranking but not the answers.** MRR 0.88 vs 0.78, correctness 3.63 vs 3.67. The
  LLM reads all five chunks, so their order inside the top 5 matters little. Reranking helps only when it
  changes *which* chunks make the top 5, and recall barely moves (89% vs 88%).
- **Self-RAG's check costs 2.8× and changes little here.** It regenerated the answer on 5 questions, and its
  correctness (3.63) is the same as naive RAG's. Haiku's answers on this corpus rarely contain unsupported
  claims, so the check has little to fix, and it cannot fix a retrieval miss: its 4 false refusals are
  naive RAG's.
- **Corrective RAG's MRR (0.93) is not comparable with the others.** It drops the chunks its grader marks
  as irrelevant (on average 2.1 chunks are left on answerable questions, none on 4 of them), so the first
  relevant chunk moves up a shorter list. The grader is strict: 7 false refusals vs 5 for naive RAG, and
  correctness 3.53 at 2× the cost.
- **Hybrid search, HyDE and parent-document retrieval do worse than naive RAG on this corpus.**
  - **Hybrid (3.57, recall 81%, 7 false refusals):** RRF rewards chunks that both lists found, so weak BM25
    matches on common words push strong vector results out.
  - **HyDE (3.60):** it is weakest on vague questions (recall 62% vs 88%). The hypothetical answer invents
    details, such as an age limit of 35 for the young-farmer discount when the real limit is under 30, and
    those details pull in the wrong chunks.
  - **Parent-document (3.43, lookups 3.1, 7 false refusals):** its 300-character child chunks match passing
    mentions, so it sends whole sections, but often the wrong sections of the right document. For the
    Kestrel question it sends the cold-store policy's introduction, not the table of rooms; for the sprayer
    question, the manual's overview, not the tank size. Document-level hit rate and recall count those as
    hits, which flatters it.
- **Every technique fails q03 ("What is the phone extension for the Irrigation & Water Coordinator?").**
  The 800-character splitter cuts the staff table after the fourth row. Priya Nair's row (ext. 220) lands
  in a chunk with no table header and without the word "extension", and no technique retrieves that chunk.
  The agent found the chunk with the header but did not read the rest of the section. This is a chunking
  bug, kept on purpose as a finding (fixing the splitter after seeing the eval would tune the baseline to the test
  questions): on a real corpus, look at where tables split.
- **Refusals:** all eleven techniques refused all 3 unanswerable questions. They differ in false refusals,
  from 1 (multi-query, agent) to 7 (hybrid, parent-document, corrective). The answer prompt tells the model
  to say "not found" rather than guess, so a retrieval miss usually shows up as a refusal (judge score 1),
  not as a wrong answer.

**How much of this is noise**

- **Each of the 27 answerable questions is 0.04 of the mean correctness.** One question moving by one
  point moves the mean by 0.04, and both the answer and the judge are single samples.
- **The same GraphRAG code scored 3.80 in one run and 3.97 in the next.** Only the order in which the
  subgraph's facts were listed to the LLM changed (a determinism fix), and that changed 8 of the 27
  question scores.
- **So treat differences under about 0.2 as noise.** What holds up: the agent is ahead; contextual
  retrieval, GraphRAG and multi-query probably help a little, but more questions would be needed to be
  sure; parent-document retrieval is probably behind on this corpus. The rest are ties.
- **Latency is rough.** It is measured with 4 questions in parallel on shared CPUs: reranking took 3.2 s in
  one run and 4.3 s in the next.
- **Doc-level hit rate is near its ceiling (93–100%) and does not separate the techniques.** With 49
  documents and 5 chunks, some right document is almost always retrieved, but often not the right part of
  it.

**Cost**

- **A full `make eval` costs about US$1.61 if every call is billed.** The 330 answers cost $0.19, the Sonnet
  judge $1.20 (three quarters of the total), and the two LLM-built indexes $0.22 once.
- **Re-running replays the response cache and is free.** Building and debugging this repository used about
  US$1.9 of API calls in total (estimated from token counts).

**Caveats:** the corpus and the questions were written for this project, by the same process that built
the techniques, and with 49 short documents every technique has an easy time. A real document collection
will behave differently: run `make eval` on your own questions before choosing a technique.
