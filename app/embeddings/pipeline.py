"""Idempotent pipeline that indexes normalized ingestion chunks in a vector store."""

from pydantic import BaseModel, Field

from app.core.exceptions import EmbeddingError
from app.document_loader.models import DocumentChunk
from app.document_loader.repository import IngestionRepository
from app.embeddings.base import EmbeddingModel
from app.vector_store.base import VectorStore


class IndexingResult(BaseModel):
    """Summary of a vector indexing operation."""

    document_id: str | None = None
    chunks_indexed: int = Field(ge=0)


class EmbeddingPipeline:
    """Read persisted chunks, generate vectors, and upsert them by stable chunk ID."""

    def __init__(
        self,
        repository: IngestionRepository,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
    ) -> None:
        self._repository = repository
        self._embedding_model = embedding_model
        self._vector_store = vector_store

    def index_document(self, document_id: str) -> IndexingResult:
        """Embed and upsert every stored chunk for one document."""
        chunks = self._repository.get_chunks(document_id=document_id)
        self._index_chunks(chunks)
        return IndexingResult(document_id=document_id, chunks_indexed=len(chunks))

    def index_all(self) -> IndexingResult:
        """Embed and upsert all stored chunks; re-runs are safe because IDs are stable."""
        chunks = self._repository.get_chunks()
        self._index_chunks(chunks)
        return IndexingResult(chunks_indexed=len(chunks))

    def _index_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Validate provider output before handing a batch to vector persistence."""
        if not chunks:
            return
        vectors = self._embedding_model.embed_documents([chunk.content for chunk in chunks])
        if len(vectors) != len(chunks) or not all(vectors):
            raise EmbeddingError("Embedding provider returned an invalid vector batch.")
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1:
            raise EmbeddingError("Embedding provider returned vectors with inconsistent dimensions.")
        self._vector_store.upsert(chunks, vectors)
