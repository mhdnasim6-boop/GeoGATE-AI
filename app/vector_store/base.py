"""Contracts and transfer objects for vector persistence adapters."""

from dataclasses import dataclass
from typing import Protocol

from app.document_loader.models import DocumentChunk


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """One vector-store match with a cosine distance and flat metadata values."""

    chunk_id: str
    content: str
    distance: float
    metadata: dict[str, str | int | float | bool]


class VectorStore(Protocol):
    """Persist vectors and search them by a query embedding."""

    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        """Create or replace vectors identified by chunk ID."""

    def query(self, query_vector: list[float], limit: int) -> list[VectorSearchResult]:
        """Return closest semantic matches in ascending distance order."""

    def delete_document(self, document_id: str) -> None:
        """Delete all vectors belonging to one document."""
