"""Embedding model and Qdrant storage."""
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from ragengine.config import Settings
from ragengine.schemas import Chunk, Hit


class Embedder:
    def __init__(self, settings: Settings):
        self._model = SentenceTransformer(
            settings.embedding_name, device=settings.device
        )
        self._prefix = settings.query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(
            texts, batch_size=32, normalize_embeddings=True
        ).tolist()

    def embed_query(self, query: str) -> list[float]:
        # BGE expects the prefix on queries only, never on documents.
        return self._model.encode(
            self._prefix + query,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()


class DenseStore:
    def __init__(self, settings: Settings):
        self._is_server = bool(settings.qdrant_url)
        if self._is_server:
            self._client = QdrantClient(url=settings.qdrant_url)
        else:
            # FastAPI serves requests from several threads.
            self._client = QdrantClient(
                path=settings.qdrant_path, force_disable_check_same_thread=True
            )
        self._name = settings.collection

    def _ensure_collection(self, dimension: int) -> None:
        if self._client.collection_exists(self._name):
            return
        self._client.create_collection(
            collection_name=self._name,
            vectors_config=models.VectorParams(
                size=dimension, distance=models.Distance.COSINE
            ),
        )
        if self._is_server:
            self._client.create_payload_index(
                collection_name=self._name,
                field_name="source",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def replace_document(
        self, source: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> None:
        """Delete old chunks for this file, then insert the new ones."""
        self._ensure_collection(len(vectors[0]))
        self._client.delete(
            collection_name=self._name,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[
                    models.FieldCondition(
                        key="source", match=models.MatchValue(value=source)
                    )
                ])
            ),
            wait=True,
        )
        points = [
            models.PointStruct(id=c.id, vector=v, payload=c.model_dump())
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), 128):
            self._client.upsert(
                collection_name=self._name,
                points=points[start:start + 128],
                wait=True,
            )

    def search(self, vector: list[float], limit: int) -> list[Hit]:
        response = self._client.query_points(
            collection_name=self._name,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        return [
            Hit(chunk=Chunk(**p.payload), score=p.score) for p in response.points
        ]

    def all_chunks(self) -> list[Chunk]:
        if not self._client.collection_exists(self._name):
            return []
        chunks, offset = [], None
        while True:
            records, offset = self._client.scroll(
                collection_name=self._name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            chunks.extend(Chunk(**r.payload) for r in records)
            if offset is None:
                return chunks

    def close(self) -> None:
        self._client.close()
