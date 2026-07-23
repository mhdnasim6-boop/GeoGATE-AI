"""Tests for the SQLite-to-vector-store embedding pipeline."""

from typing import Any

from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.document_loader.repository import IngestionRepository
from app.document_loader.service import DocumentIngestionService
from app.embeddings.pipeline import EmbeddingPipeline


class FakeEmbeddingModel:
    """Deterministic embedding double that avoids model downloads in unit tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class RecordingVectorStore:
    """Record vector writes without requiring a local Chroma installation."""


    def __init__(self) -> None:
        self.chunks: list[Any] = []
        self.vectors: list[Any] = []

    def upsert(self, chunks, vectors) -> None:
        self.chunks.extend(chunks)
        self.vectors.extend(vectors)

    def query(self, query_vector, limit):
        return []

    def delete_document(self, document_id):
        del document_id


def test_embedding_pipeline_indexes_persisted_chunks_with_complete_metadata(tmp_path):
    """Every SQLite chunk should be embedded once and retain provenance before storage."""
    source = tmp_path / "geology.txt"
    source.write_text("# Igneous Rocks\n## Granite\nGranite forms by slow cooling of magma.")
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'rag.db'}",
        log_dir=tmp_path / "logs",
        ingestion_chunk_size=200,
        ingestion_chunk_overlap=20,
    )
    database = SQLiteDatabase(settings.database_url)
    database.initialize()
    ingestion = DocumentIngestionService(settings=settings)
    document = ingestion.ingest(source)
    vector_store = RecordingVectorStore()

    result = EmbeddingPipeline(
        repository=IngestionRepository(database),
        embedding_model=FakeEmbeddingModel(),
        vector_store=vector_store,
    ).index_document(document.document_id)

    assert result.chunks_indexed == 1
    assert vector_store.chunks[0].document_name == "geology.txt"
    assert vector_store.chunks[0].page_number == 1
    assert vector_store.chunks[0].chapter == "Igneous Rocks"
    assert len(vector_store.vectors) == 1
    assert vector_store.vectors[0][1] == 1.0
