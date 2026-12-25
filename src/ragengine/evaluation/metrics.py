"""Retrieval metrics that need no LLM."""
import numpy as np

from ragengine.schemas import Hit


def first_relevant_rank(hits: list[Hit], source: str, gold_pages: list[int]) -> int:
    """Rank of the first chunk touching a gold page, or 0 if none does."""
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk.source == source and set(hit.chunk.pages) & set(gold_pages):
            return rank
    return 0


def paired_bootstrap_ci(
    baseline: list[float], system: list[float], samples: int = 10_000
) -> tuple[float, float]:
    """95% interval for the mean improvement on the same questions."""
    diff = np.array(system) - np.array(baseline)
    rng = np.random.default_rng(42)
    means = rng.choice(diff, size=(samples, len(diff))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)
