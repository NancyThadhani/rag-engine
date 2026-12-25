from sentence_transformers import CrossEncoder

from ragengine.config import Settings
from ragengine.schemas import Hit


class Reranker:
    def __init__(self, settings: Settings):
        self._model = CrossEncoder(settings.reranker_name, device=settings.device)

    def rerank(self, query: str, hits: list[Hit], limit: int) -> list[Hit]:
        if not hits:
            return []
        scores = self._model.predict(
            [(query, h.chunk.text) for h in hits],
            batch_size=16,
            show_progress_bar=False,
        )
        rescored = [
            h.model_copy(update={"score": float(s)})
            for h, s in zip(hits, scores, strict=True)
        ]
        return sorted(rescored, key=lambda h: h.score, reverse=True)[:limit]
