"""Keyword search with BM25 (`rank_bm25`).

BM25 scores a chunk by how many query words it contains, weighting rare words more and
long chunks less. It has no idea what words *mean*, but it is excellent at exact matches
such as error codes ("E-47"), item codes ("SV-DRN-01") and names.

The tokenizer keeps hyphenated codes whole ("pd-214") *and* adds their parts ("pd", "214"),
so both "PD-214" and "PD 214" match.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from rag_patterns.core.types import Chunk, ScoredChunk

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an and are as at be been but by can do does for from had has have how i if in into is it
    its me my of on or our should so than that the their them then there these they this to was
    we were what when where which who why will with you your""".split()
)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in TOKEN_RE.findall(text.lower()):
        tok = tok.strip(".")
        if not tok or tok in STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok or "." in tok:
            tokens.extend(p for p in re.split(r"[-.]", tok) if p and p not in STOPWORDS)
    return tokens


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(f"{c.title}\n{c.text}") for c in chunks])

    def search(self, query: str, k: int = 5) -> list[ScoredChunk]:
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            ScoredChunk(chunk=self.chunks[i], score=float(scores[i]), rank=r + 1, source="bm25")
            for r, i in enumerate(order)
            if scores[i] > 0
        ]
