"""Lazy Sentence Transformers adapter used by the production embedding pipeline."""

from typing import Any

from app.core.exceptions import EmbeddingError


class SentenceTransformerEmbeddingModel:
    """Generate normalized semantic vectors with a local SentenceTransformer model."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any | None = None

    @property
    def _loaded_model(self) -> Any:
        """Load the model only when indexing or querying actually begins."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self._model_name)
            except (ImportError, OSError, RuntimeError) as error:
                raise EmbeddingError(
                    f"Unable to load embedding model '{self._model_name}'."
                ) from error
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return one normalized dense vector per supplied document text."""
        if not texts:
            return []
        try:
            vectors = self._loaded_model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vectors.tolist()
        except (ValueError, RuntimeError) as error:
            raise EmbeddingError("Unable to generate document embeddings.") from error

    def embed_query(self, text: str) -> list[float]:
        """Return one normalized dense vector for a non-empty query."""
        if not text.strip():
            raise EmbeddingError("Cannot generate an embedding for an empty query.")
        return self.embed_documents([text])[0]
