"""Typed results returned by keyword, semantic, and hybrid retrieval."""

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """A retrieval result carrying source context needed for grounded generation."""

    chunk_id: str
    document_id: str
    content: str = Field(min_length=1)
    book_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chapter: str = Field(min_length=1)
    section: str = "Unspecified"
    source_type: str = Field(min_length=1)
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    hybrid_score: float = 0.0
    rerank_score: float | None = None
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class KeywordSearchResult(RetrievedChunk):
    """A keyword match scored from SQLite FTS5 BM25 relevance."""
