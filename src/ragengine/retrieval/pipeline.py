"""One entry point, four modes. The modes are the benchmark's ablation."""
import time
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum

from ragengine.config import Settings
from ragengine.reranking.cross_encoder import Reranker
from ragengine.retrieval.dense import DenseStore, Embedder
from ragengine.retrieval.fusion import reciprocal_rank_fusion
from ragengine.retrieval.sparse import BM25Index
from ragengine.schemas import SearchResult


class Mode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@contextmanager
def _timed(timings: dict[str, float], name: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = (time.perf_counter() - start) * 1000


class RetrievalPipeline:
    def __init__(self, settings: Settings):
        self._s = settings
        self._store = DenseStore(settings)
        chunks = self._store.all_chunks()
        if not chunks:
            self._store.close()
            raise RuntimeError("Index is empty. Run scripts/ingest.py first.")
        self._bm25 = BM25Index(chunks)
        self._embedder = Embedder(settings)
        self._reranker = Reranker(settings)

    def search(
        self, query: str, mode: Mode = Mode.HYBRID_RERANK, top_k: int | None = None
    ) -> SearchResult:
        query = query.strip()
        if not query:
            raise ValueError("Query must not be empty.")

        top_k = top_k or self._s.final_top_k
        limit = max(top_k, self._s.candidates_per_retriever)
        timings: dict[str, float] = {}
        rankings = {}

        with _timed(timings, "total"):
            if mode != Mode.BM25:
                with _timed(timings, "embed"):
                    vector = self._embedder.embed_query(query)
                with _timed(timings, "dense"):
                    rankings["dense"] = self._store.search(vector, limit)
            if mode != Mode.DENSE:
                with _timed(timings, "bm25"):
                    rankings["bm25"] = self._bm25.search(query, limit)

            pool = max(top_k, self._s.rerank_candidates)
            hits = reciprocal_rank_fusion(rankings, self._s.rrf_k, pool)

            if mode == Mode.HYBRID_RERANK:
                with _timed(timings, "rerank"):
                    hits = self._reranker.rerank(query, hits, top_k)

        return SearchResult(hits=hits[:top_k], timings_ms=timings)

    def close(self) -> None:
        self._store.close()
