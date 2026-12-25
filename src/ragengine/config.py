"""All tunable values live here so every benchmark run is reproducible."""
import re

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="RAG_", extra="ignore"
    )

    # Storage: a set qdrant_url uses the server, otherwise a local folder.
    qdrant_url: str | None = None
    qdrant_path: str = "data/qdrant"

    # Models
    embedding_name: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: str = "cpu"

    # Any OpenAI-compatible API works. The judge differs from the generator.
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_name: str = "openai/gpt-oss-120b"
    judge_name: str = "openai/gpt-oss-20b"

    # Ingestion. 400 leaves room for the query in the reranker's 512 tokens.
    chunk_max_tokens: int = 400
    enable_ocr: bool = False
    add_document_title: bool = True

    # Retrieval
    candidates_per_retriever: int = 30
    rrf_k: int = 60
    rerank_candidates: int = 20
    final_top_k: int = 5

    @property
    def collection(self) -> str:
        """One collection per embedding model, so vectors never mix."""
        slug = re.sub(r"[^a-z0-9]+", "_", self.embedding_name.lower())
        return f"chunks_{slug}"

    def require_key(self) -> str:
        if not self.llm_api_key:
            raise RuntimeError("Set RAG_LLM_API_KEY in .env")
        return self.llm_api_key
