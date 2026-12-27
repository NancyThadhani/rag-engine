import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from openai import OpenAIError
from pydantic import BaseModel, Field

from ragengine.config import Settings
from ragengine.generation.answerer import Answerer
from ragengine.retrieval.pipeline import Mode, RetrievalPipeline
from ragengine.schemas import Answer

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, pattern=r"\S")
    mode: Mode = Mode.HYBRID


class AskResponse(BaseModel):
    answer: Answer
    timings_ms: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    app.state.answerer = Answerer(settings)
    app.state.pipeline = RetrievalPipeline(settings)
    app.state.pipeline.search("warm up")
    yield
    app.state.pipeline.close()


app = FastAPI(title="RAG engine", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> AskResponse:
    result = request.app.state.pipeline.search(body.question, body.mode)
    try:
        answer = request.app.state.answerer.answer(body.question, result.hits)
    except OpenAIError as error:
        logger.exception("LLM call failed")
        raise HTTPException(502, "The language model is unavailable.") from error
    return AskResponse(answer=answer, timings_ms=result.timings_ms)
