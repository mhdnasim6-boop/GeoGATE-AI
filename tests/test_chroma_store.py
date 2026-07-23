"""Integration test for the Chroma adapter when ChromaDB is installed locally."""

import pytest

from app.document_loader.models import DocumentChunk, SourceType


def test_chroma_store_round_trips_required_retrieval_metadata(tmp_path):
    """Vector results must retain book name, page, and chapter metadata."""
    pytest.importorskip("chromadb")
    from app.vector_store.chroma_store import ChromaVectorStore

    store = ChromaVectorStore(tmp_path / "chroma", "test_chunks")
    chunk = DocumentChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        document_name="geology.pdf",
        page_number=7,
        chapter="Metamorphism",
        section="Foliation",
        source_type=SourceType.PDF,
        chunk_index=0,
        content="Foliation develops under directed pressure.",
    )
    store.upsert([chunk], [[1.0, 0.0]])

    results = store.query([1.0, 0.0], limit=1)

    assert results[0].metadata["book_name"] == "geology.pdf"
    assert results[0].metadata["page_number"] == 7
    assert results[0].metadata["chapter"] == "Metamorphism"
