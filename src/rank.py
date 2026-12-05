"""Reciprocal rank fusion (RRF): merge ranked lists without comparing their scores.

Each item scores 1 / (RRF_K + rank) in every list it appears in (rank from 1),
summed over lists. Items ranked well by several lists win. Only positions
count, so lists with incomparable scores (cosine similarity, BM25 from
different indexes) can be merged directly.
"""
from collections.abc import Iterable

RRF_K = 60  # standard constant from the RRF paper; damps the top ranks' dominance


def fuse(rankings: Iterable[list[int]]) -> dict[int, float]:
    """Fused score per id; sort by it, descending, for the merged order."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (RRF_K + rank)
    return scores
