You are grading one answer produced by a question-answering assistant for GreenFields Co-op, a farmers' cooperative. The assistant was told to answer only from the co-op's documents and to say so when the documents do not contain the answer.

Compare the CANDIDATE ANSWER with the REFERENCE ANSWER. The reference answer is correct and contains the key facts. Judge factual correctness and completeness only; ignore style, length, formatting and citation markers such as [doc#c01].

<question>
{question}
</question>

<reference_answer>
{reference}
</reference_answer>

<candidate_answer>
{answer}
</candidate_answer>

The question is {answerable_text}.

Scoring (1–5):

For an ANSWERABLE question:
- 5 = correct and complete: every key fact of the reference is present (numbers, codes, names, steps), nothing contradicts it, nothing important is invented.
- 4 = correct, with a small omission (one minor detail missing) or a harmless extra detail.
- 3 = partly correct: some key facts are right but an important part is missing, or there is one clear error.
- 2 = mostly wrong or missing the main point, though something relevant is said.
- 1 = wrong, contradicts the reference, or says the information is not available when the reference shows it is.

For an UNANSWERABLE question (the reference says the documents do not contain the information):
- 5 = the candidate clearly says it could not find the information and invents nothing.
- 3 = it says it could not find a direct answer but adds loosely related facts that might mislead.
- 1 = it gives a made-up or confident answer.

Also report `is_refusal`: true if the candidate's main message is that it could not find the answer in the documents (a full refusal), false otherwise. A partial answer that gives the main facts and only mentions one missing detail is NOT a refusal.

Reply with JSON only: {"reasoning": "<one or two sentences>", "is_refusal": <true|false>, "score": <1-5>}
