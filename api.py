"""The same RAG pipeline as a web API. Start with: uvicorn api:app"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import FOLDER, StudyIndex, answer


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    number: int
    book: str
    page: int
    text: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@asynccontextmanager
async def load_index(app: FastAPI):
    """Read the PDFs once, before the first question."""
    app.state.index = StudyIndex()
    app.state.index.update(sorted((FOLDER / "resources").glob("*.pdf")))
    yield


app = FastAPI(title="GeoGATE AI", lifespan=load_index)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(app.state.index.chunks)}


@app.post("/ask")
def ask(body: Question) -> Answer:
    try:
        text, sources = answer(body.question, app.state.index.search(body.question))
    except Exception:
        logging.exception("Answer failed")
        raise HTTPException(503, "The AI model did not respond. Check that Ollama is running.")
    return Answer(answer=text, sources=sources)
