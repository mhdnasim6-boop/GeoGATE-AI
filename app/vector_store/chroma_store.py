"""ChromaDB adapter with durable, metadata-complete vector records."""

import json
from pathlib import Path
from typing import Any

from app.core.exceptions import VectorStoreError
from app.document_loader.models import DocumentChunk
from app.vector_store.base import VectorSearchResult


class ChromaVectorStore:
    """Store normalized chunks in Chroma using cosine distance for semantic search."""

    def __init__(self, persist_directory: Path, collection_name: str) -> None:
        self._persist_directory = persist_directory
        self._collection_name = collection_name
        self._collection: Any | None = None

    @property
    def _active_collection(self) -> Any:
        """Create the durable Chroma collection on first use, not during imports."""
        if self._collection is None:
            try:
                import chromadb

                self._persist_directory.mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=str(self._persist_directory))
                self._collection = client.get_or_create_collection(
                    name=self._collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                raise VectorStoreError("Unable to initialize the Chroma vector store.") from error
        return self._collection

    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        """Persist vectors and all retrieval-required metadata using stable chunk IDs."""
        if len(chunks) != len(vectors):
            raise VectorStoreError("Every chunk must have exactly one embedding vector.")
        if not chunks:
            return
        try:
            self._active_collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                documents=[chunk.content for chunk in chunks],
                embeddings=vectors,
                metadatas=[self._to_chroma_metadata(chunk) for chunk in chunks],
            )
        except (RuntimeError, ValueError, TypeError) as error:
            raise VectorStoreError("Unable to persist chunk vectors in Chroma.") from error

    def query(self, query_vector: list[float], limit: int) -> list[VectorSearchResult]:
        """Search Chroma and translate its nested response into typed matches."""
        if not query_vector or limit < 1:
            return []
        try:
            response = self._active_collection.query(
                query_embeddings=[query_vector],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )
        except (RuntimeError, ValueError, TypeError) as error:
            raise VectorStoreError("Unable to query vectors from Chroma.") from error

        ids = response.get("ids", [[]])[0]
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]
        return [
            VectorSearchResult(
                chunk_id=str(chunk_id),
                content=str(content or ""),
                distance=float(distance),
                metadata=dict(metadata or {}),
            )
            for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances, strict=True)
        ]

    def delete_document(self, document_id: str) -> None:
        """Remove stale vectors before a document is permanently deleted or replaced."""
        try:
            self._active_collection.delete(where={"document_id": document_id})
        except (RuntimeError, ValueError, TypeError) as error:
            raise VectorStoreError("Unable to delete document vectors from Chroma.") from error

    @staticmethod
    def _to_chroma_metadata(chunk: DocumentChunk) -> dict[str, str | int | bool]:
        """Flatten metadata because Chroma records only scalar metadata values."""
        return {
            "document_id": chunk.document_id,
            "document_name": chunk.document_name,
            "book_name": chunk.document_name,
            "page_number": chunk.page_number,
            "chapter": chunk.chapter,
            "section": chunk.section,
            "source_type": chunk.source_type.value,
            "chunk_index": chunk.chunk_index,
            "page_metadata_json": json.dumps(chunk.metadata, ensure_ascii=False),
        }
