"""Cross-encoder reranking adapters for hybrid retrieval candidates."""

from typing import Any, Protocol

from app.core.exceptions import EmbeddingError
from app.retrieval.models import RetrievedChunk


class Reranker(Protocol):
    """Score query/chunk pairs more precisely than a bi-encoder similarity search."""

    def score(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        """Return one score per candidate, preserving candidate order."""


class SentenceTransformersReranker:
    """Lazy CrossEncoder adapter for production-quality second-stage reranking."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any | None = None

    @property
    def _loaded_model(self) -> Any:
        """Defer model loading and download until reranking is actually requested."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self._model_name)
            except (ImportError, OSError, RuntimeError) as error:
                raise EmbeddingError(f"Unable to load reranker model '{self._model_name}'.") from error
        return self._model

    def score(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        """Produce one cross-encoder relevance score for every candidate chunk."""
        if not chunks:
            return []
        try:
            scores = self._loaded_model.predict([(query, chunk.content) for chunk in chunks])
            return [float(score) for score in scores]
        except (ValueError, RuntimeError) as error:
            raise EmbeddingError("Unable to rerank retrieval candidates.") from error


class IdentityReranker:
    """Deterministic fallback useful for local testing and explicit opt-out scenarios."""

    def score(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        """Preserve hybrid relevance as the reranking signal."""
        del query
        return [chunk.hybrid_score for chunk in chunks]
