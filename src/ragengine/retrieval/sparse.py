"""BM25 keyword search, rebuilt from Qdrant so the two never drift apart."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from ragengine.schemas import Chunk, Hit

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,_/\-][a-z0-9]+)*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SEPARATOR = re.compile(r"[.,_/\-]")
_STOPWORDS = frozenset([
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "will", "with",
])


def tokenize(text: str) -> list[str]:
    """Keep numbers whole; index compounds both whole and in parts."""
    tokens: list[str] = []
    for raw in _TOKEN.findall(text.lower()):
        if _NUMBER.fullmatch(raw):
            tokens.append(raw.replace(",", ""))
            continue
        tokens.append(raw)
        parts = _SEPARATOR.split(raw)
        if len(parts) > 1:
            tokens.extend(parts)
    return [t for t in tokens if t not in _STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self._chunks = chunks
        self._bm25 = (
            BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
        )

    def search(self, query: str, limit: int) -> list[Hit]:
        terms = tokenize(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        hits: list[Hit] = []
        for i in np.argsort(-scores, kind="stable"):
            # Check for a real match. Scores can be <= 0 in tiny corpora.
            if any(t in self._bm25.doc_freqs[i] for t in terms):
                hits.append(Hit(chunk=self._chunks[i], score=float(scores[i])))
                if len(hits) == limit:
                    break
        return hits
