"""Reciprocal Rank Fusion (RRF): merge several rankings into one.

Different retrievers produce scores on different scales (BM25 scores can be 25.3, cosine
similarities are between -1 and 1), so adding scores directly is meaningless. RRF ignores
the scores and uses only the *ranks*:

    rrf_score(chunk) = sum over rankings of  1 / (k + rank_in_that_ranking)

A chunk that appears near the top of several rankings wins. k = 60 is the value from the
original paper (Cormack et al., 2009); it stops the very first rank from dominating.
"""

from __future__ import annotations

from rag_patterns.core.types import ScoredChunk


def reciprocal_rank_fusion(rankings: dict[str, list[ScoredChunk]], k: int = 60, top_n: int | None = None) -> list[ScoredChunk]:
    """Fuse named rankings. Each result's `extra` holds its rank in every input ranking
    (e.g. {"bm25_rank": 1, "vector_rank": 7}), which is what the demo shows."""
    scores: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}
    ranks: dict[str, dict[str, int | None]] = {}
    for name, ranking in rankings.items():
        for sc in ranking:
            cid = sc.chunk.id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + sc.rank)
            chunks.setdefault(cid, sc)
            ranks.setdefault(cid, {})[f"{name}_rank"] = sc.rank
    order = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    if top_n is not None:
        order = order[:top_n]
    fused = []
    for new_rank, cid in enumerate(order, start=1):
        extra = {f"{name}_rank": ranks[cid].get(f"{name}_rank") for name in rankings}
        fused.append(ScoredChunk(chunk=chunks[cid].chunk, score=scores[cid], rank=new_rank, source="rrf", extra=extra))
    return fused
