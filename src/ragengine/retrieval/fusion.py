"""Reciprocal Rank Fusion: combines ranks, not incompatible raw scores."""
from collections import defaultdict

from ragengine.schemas import Chunk, Hit


def reciprocal_rank_fusion(
    rankings: dict[str, list[Hit]], k: int, limit: int
) -> list[Hit]:
    scores: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    chunks: dict[str, Chunk] = {}

    for name, hits in rankings.items():
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk.id] += 1.0 / (k + rank)
            ranks[hit.chunk.id][name] = rank
            chunks[hit.chunk.id] = hit.chunk

    ordered = sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
    return [Hit(chunk=chunks[i], score=scores[i], ranks=ranks[i]) for i in ordered]
