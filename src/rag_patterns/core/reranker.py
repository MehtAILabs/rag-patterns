"""Cross-encoder reranking with `cross-encoder/ms-marco-MiniLM-L-6-v2` (local, CPU).

An embedding model encodes the question and each chunk *separately* and compares two
vectors. A cross-encoder reads the question and the chunk *together* in one pass, so it
can judge relevance much more precisely, but it is too slow to run over a whole corpus.
The usual pattern: retrieve ~20 candidates cheaply, then let the cross-encoder re-order them.

The model outputs a relevance logit (higher = more relevant; roughly, > 0 means "relevant").
"""

from __future__ import annotations

import threading
from functools import lru_cache

from rag_patterns.config import get_settings
from rag_patterns.core.types import ScoredChunk


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or get_settings().reranker_model
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(question, t) for t in texts], show_progress_bar=False)]

    def rerank(self, question: str, candidates: list[ScoredChunk], top_n: int = 5) -> list[ScoredChunk]:
        """Return the `top_n` candidates re-ordered by cross-encoder score.
        Each result keeps its original rank in `extra["before_rank"]`."""
        scores = self.score(question, [c.chunk.text for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:top_n]
        return [
            ScoredChunk(
                chunk=candidates[i].chunk,
                score=scores[i],
                rank=new_rank + 1,
                source="cross-encoder",
                extra={"before_rank": candidates[i].rank, "before_score": round(candidates[i].score, 4)},
            )
            for new_rank, i in enumerate(order)
        ]


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker()
