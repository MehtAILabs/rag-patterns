"""Prepared demo questions and on-screen captions, shared by the Streamlit app (which shows
the captions in its "Demo mode" banner) and the Playwright recording scripts (which type the
questions). For each technique: one question where it does well, one that shows a limit.

Captions make claims about what the viewer will see, so each one must be checked against a
real run before a video is recorded. `verified=True` means the retrieval claims in the
captions were checked against the actual results. Plans with
`verified=False` were designed but not yet checked, because their techniques need the LLM;
the recorder prints a warning for them.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DemoQuestion:
    question: str
    caption: str  # shown in the banner after the answer appears


@dataclass
class DemoPlan:
    intro: str  # shown before the first question
    focus: str  # what to look at in the trace panel
    questions: list[DemoQuestion] = field(default_factory=list)
    verified: bool = False  # captions checked against a real run


DEMOS: dict[str, DemoPlan] = {
    "naive": DemoPlan(
        intro="Naive RAG embeds the question, finds the 5 most similar chunks by cosine similarity and answers from them.",
        focus="each retrieved chunk and its cosine-similarity score",
        verified=True,
        questions=[
            DemoQuestion(
                "How deep should GF Amberline winter wheat be drilled?",
                "Does well: the question uses the wheat guide's own words, so all 5 chunks come from that guide, "
                "including the Drilling section that holds the depth.",
            ),
            DemoQuestion(
                "Who should I call if a pivot irrigating Zone A stops with ALARM 3?",
                "Limitation: all 5 chunks come from the CP-3 pivot manual, but not the one with the ALARM 3 steps (report "
                "to the Equipment & Workshop Manager), and the staff directory with the name and extension is never "
                "retrieved. The answer can't say whom to call.",
            ),
        ],
    ),
    "hybrid": DemoPlan(
        intro="Hybrid search runs BM25 keyword search AND vector search, then merges both rankings with reciprocal rank fusion (RRF).",
        focus="the keyword ranking next to the vector ranking, and the fused ranking with each list's rank",
        verified=True,
        questions=[
            DemoQuestion(
                "What should an operator do when the HT-450 shows code F-12?",
                "Does well: BM25 matches the exact code 'F-12', so all three chunks of the F-12 procedure make the top 5, "
                "including steps 4–5, which vector search alone ranked 7th.",
            ),
            DemoQuestion(
                "Can young farmers get a discount?",
                "Limitation: BM25's top hits for 'young farmers' are about aphids and apple scab. RRF rewards chunks found by "
                "BOTH lists, so chunks ranked 15th–19th in each beat vector search's best. The membership policy's Youth "
                "Grower section, with the fee waiver, drops out: the answer finds the age limit, but no discount.",
            ),
        ],
    ),
    "rerank": DemoPlan(
        intro="Reranking fetches 20 candidates with vector search, then a cross-encoder reads question + chunk together and keeps the best 5.",
        focus="the ranking before vs after the cross-encoder, and how far each chunk moved",
        verified=True,
        questions=[
            DemoQuestion(
                "What is the re-entry interval after a field has been sprayed with mancozeb?",
                "Does well: the cross-encoder reads the question and each chunk together, and moves the chemical-safety "
                "chunk with the re-entry table from rank 3 to rank 1.",
            ),
            DemoQuestion(
                "What should an operator do when the HT-450 shows code F-12?",
                "Limitation: this general-purpose cross-encoder (trained on web search) ranks a booking-policy chunk about "
                "operators first and drops the F-12 procedure steps from the top 5; only the fault-code table row is left. "
                "Reranking can hurt.",
            ),
        ],
    ),
    "hyde": DemoPlan(
        intro="Query rewriting + HyDE: an LLM rewrites the question and writes a hypothetical answer; we search with all three and fuse the results.",
        focus="the original question, the rewritten query, the hypothetical document and what each one retrieves",
        verified=True,
        questions=[
            DemoQuestion(
                "After the July 2026 blight outbreak, what did the potato harvester have to go through before leaving Zone B, and what does that involve?",
                "Strength, partly: the question never names the TL-2 harvester. The original question ranks the TL-2 "
                "wash-down section 7th; the rewrite and the hypothetical answer rank it 4th, so it makes the top 5 (naive "
                "RAG misses it). But only the section's opening comes back, not the four steps, so the answer can't list them.",
            ),
            DemoQuestion(
                "Can young farmers get a discount?",
                "Limitation: naive RAG answers this one well. Here the hypothetical answer invents an age limit of 35 (the "
                "real one is under 30), the rewrite pulls in general membership text, and the chunk with the fee waiver "
                "drops out of the top 5. The answer can't say what the discount is.",
            ),
        ],
    ),
    "multi_query": DemoPlan(
        intro="Multi-query / RAG-Fusion: an LLM writes several search queries, each is searched, and the rankings are fused.",
        focus="the generated queries, each query's own results, and the merged ranking",
        verified=True,
        questions=[
            DemoQuestion(
                "Who should I call if a pivot irrigating Zone A stops with ALARM 3?",
                "Does well: the LLM's queries q3 and q1 rank the staff directory 1st and 4th, so it makes the fused top 5 "
                "(naive RAG ranks it 7th), and the answer names the Equipment & Workshop Manager, though not the person. "
                "This varies: in 4 of 9 fresh runs a query reached the directory.",
            ),
            DemoQuestion(
                "How far in advance can an Associate Member book the Granmaster CX-9 combine, and what does it cost per hectare?",
                "Limitation: query q2 ('Granmaster CX-9 combine hire rate per hectare') finds the price list at rank 2, but "
                "no other query finds it. RRF rewards chunks that several queries agree on, so the price list drops out of "
                "the top 5 and the answer says the per-hectare cost is not in the passages.",
            ),
        ],
    ),
    "parent_document": DemoPlan(
        intro="Parent-document retrieval searches small 300-character chunks, then returns the whole section (the parent) each one belongs to.",
        focus="the small chunk that matched and the parent section returned in its place",
        verified=True,
        questions=[
            DemoQuestion(
                "What cleaning steps must the Tuberlift TL-2 go through before leaving a blight-affected field?",
                "Does well: naive RAG only finds the end of the TL-2 wash-down section, after the steps. Here one small "
                "chunk matches and the whole section comes back, with all four steps.",
            ),
            DemoQuestion(
                "Summarize the main decisions made at the 2026 AGM.",
                "Limitation: the tiny chunks match short passing mentions of the AGM in other documents, and the AGM "
                "minutes themselves are not in the top 5 (naive RAG's larger chunks found them).",
            ),
        ],
    ),
    "contextual": DemoPlan(
        intro="Contextual retrieval: when the index was built, an LLM wrote one or two sentences situating each chunk in its document; that context was embedded with the chunk.",
        focus="each chunk with and without its added context, and the ranking with vs without context",
        verified=True,
        questions=[
            DemoQuestion(
                "Which zone draws water through gate S2 and on which days?",
                "Does well: with the added context, 4 of the top 5 chunks come from the Zone B schedule (2 without). The "
                "furrow-irrigation chunk for the gate S2 block rises from 18th to 3rd, because its context says which "
                "zone and gate it belongs to.",
            ),
            DemoQuestion(
                "Who owns the farm where the Copperfield barley trial will take place?",
                "Limitation: context helps each chunk stand alone, but the trial (board minutes) and the farm's owner "
                "(staff directory) are in different documents. The directory is not retrieved, and the answer stops at "
                "Cedar Hollow Farm.",
            ),
        ],
    ),
    "corrective": DemoPlan(
        intro="Corrective RAG grades every retrieved chunk for relevance; if none pass it retries with a rewritten query, and if that fails it says 'not found'.",
        focus="the relevance grades, the decision and the retry",
        verified=True,
        questions=[
            DemoQuestion(
                "Does GreenFields Co-op offer crop insurance to its members?",
                "Does well: all 5 chunks are graded not relevant, so the LLM rewrites the query and a hybrid search "
                "tries again. Nothing passes, so it says 'not found' without ever calling the answer step.",
            ),
            DemoQuestion(
                "Summarize the main decisions made at the 2026 AGM.",
                "Limitation: the grader is right that 4 of the 5 chunks are not about the AGM, but grading can only "
                "remove chunks. One passed, so there is no retry, and the AGM's five resolutions never reach the LLM: "
                "the answer says the formal resolutions are not recorded.",
            ),
        ],
    ),
    "self_rag": DemoPlan(
        intro="Self-RAG-style answer check: after answering, the LLM checks every claim against the chunks it cites, and the answer is rewritten once if a claim is unsupported.",
        focus="the citation check, the claim-by-claim groundedness check and the cited chunks",
        verified=True,
        questions=[
            DemoQuestion(
                "Give an overview of how GreenFields manages the risk of pests and diseases.",
                "Does well: the check flags one claim, because the early-blight chunk it cites never mentions tomatoes. "
                "The answer is rewritten and checked again, and every claim is supported. The rewrite also dropped two "
                "supported claims, so the overview got shorter.",
            ),
            DemoQuestion(
                "Who should I call if a pivot irrigating Zone A stops with ALARM 3?",
                "Limitation: retrieval is the same as naive RAG, so the staff directory is never retrieved. Every claim "
                "in the answer is supported, so the check keeps it, although it can't say whom to call. Grounded is "
                "not the same as complete.",
            ),
        ],
    ),
    "graph_rag": DemoPlan(
        intro="GraphRAG: an LLM extracted entities and relations from every section into a knowledge graph. We expand two hops from the question's entities, and an LLM picks the facts that answer it.",
        focus="the entities found in the question, the subgraph, and the facts the LLM picked",
        verified=True,
        questions=[
            DemoQuestion(
                "Who owns the farm where the Copperfield barley trial will take place?",
                "Does well: the LLM picks 4 of 97 facts that chain Copperfield → Plot 7 → Cedar Hollow Farm ← Joseph "
                "Mbeki. The last one comes from the staff directory, which vector search ranks only 6th. The answer "
                "names Mbeki's farm, but hedges: the directory says he farms it, not that he owns it.",
            ),
            DemoQuestion(
                "What temperature is the Kestrel Cold Store kept at for apples?",
                "Limitation: graph extraction is lossy. No fact holds the apple temperature (it is in a table in the "
                "cold-store policy), so the picked facts don't answer it, that section never reaches the context, and "
                "the answer says it couldn't find it. Naive RAG gets this right in the eval (q02).",
            ),
        ],
    ),
    "agentic": DemoPlan(
        intro="Agentic RAG: an LLM agent decides which retriever to call (keyword, vector, reranked, section reader, graph), reads the results and repeats.",
        focus="the agent's step-by-step tool calls and what each returned",
        verified=True,
        questions=[
            DemoQuestion(
                "How far in advance can an Associate Member book the Granmaster CX-9 combine, and what does it cost per hectare?",
                "Does well: the first search finds the CX-9 hire rate but not the booking window, so the agent searches "
                "again for how far ahead Associate Members can book. The answer has both: 10 days and $48 per hectare. "
                "Multi-query RAG missed the price on this question.",
            ),
            DemoQuestion(
                "Who should I call if a pivot irrigating Zone A stops with ALARM 3?",
                "Limitation: in 3 tool calls the agent finds the directory's zone list and reads the alarm section, "
                "which both say to call the Equipment & Workshop Manager. It never looks up who holds that role, so "
                "there is no name or extension (Samuel Whitfield, ext. 214), after about 6× naive RAG's tokens.",
            ),
        ],
    ),
}


NO_LLM_NOTE = "Retrieval only: no API key was set for this recording, so no answer is generated."


def demo_caption(technique: str, question: str | None, has_result: bool, llm_available: bool = True) -> str:
    plan = DEMOS.get(technique)
    if plan is None:
        return "Pick a technique, ask a question, then open the trace panel."
    note = "" if llm_available else f" ({NO_LLM_NOTE})"
    if not has_result or not question:
        return plan.intro + " Next: we ask a question." + note
    for i, dq in enumerate(plan.questions, start=1):
        if dq.question.strip().lower() == question.strip().lower():
            return f"Question {i} of {len(plan.questions)}. {dq.caption} ↓ Open the trace to see {plan.focus}."
    return f"Open 'Retrieved chunks & trace' to see {plan.focus}."
