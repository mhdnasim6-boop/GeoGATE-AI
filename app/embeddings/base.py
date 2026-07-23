"""Port for interchangeable embedding providers."""

from typing import Protocol


class EmbeddingModel(Protocol):
    """Generate comparable dense vectors for documents and queries."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of source texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one end-user search query."""
