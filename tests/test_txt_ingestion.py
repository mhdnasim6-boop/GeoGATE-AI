"""End-to-end unit tests using the dependency-free TXT loader."""

import json

from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.document_loader.service import DocumentIngestionService
from app.document_loader.txt_loader import TXTDocumentLoader


def test_txt_loader_preserves_headings_and_form_feed_pages(tmp_path):
    """Markdown headings and form feeds should become chunk-ready page context."""
    source = tmp_path / "geology.txt"
    source.write_text("# Chapter One\n## Minerals\nQuartz content.\f## Silicates\nFeldspar content.")

    loaded = TXTDocumentLoader().load(source)

    assert len(loaded.pages) == 2
    assert loaded.pages[0].chapter == "Chapter One"
    assert loaded.pages[0].section == "Minerals"
    assert loaded.pages[1].section == "Silicates"
    assert loaded.metadata.document_name == "geology.txt"


def test_service_stores_chunk_metadata_separately_from_content(tmp_path):
    """Ingestion writes normalized text and metadata into their respective tables."""
    source = tmp_path / "notes.txt"
    source.write_text("# Chapter One\n## Rocks\nIgneous rocks form from molten material.")
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'ingestion.db'}",
        log_dir=tmp_path / "logs",
        ingestion_chunk_size=200,
        ingestion_chunk_overlap=20,
    )
    database = SQLiteDatabase(settings.database_url)
    database.initialize()

    result = DocumentIngestionService(settings=settings).ingest(source)

    with database.connection() as connection:
        content = connection.execute("SELECT content FROM document_chunks").fetchone()[0]
        metadata = connection.execute(
            "SELECT document_name, page_number, chapter, section, source_type FROM chunk_metadata"
        ).fetchone()
        page_metadata = connection.execute(
            "SELECT chapter, section FROM document_page_metadata WHERE page_number = 1"
        ).fetchone()
        warning_value = connection.execute(
            "SELECT metadata_value FROM document_metadata WHERE metadata_key = 'extraction_warnings'"
        ).fetchone()[0]

    assert result.chunks_created == 1
    assert "Igneous rocks" in content
    assert tuple(metadata) == ("notes.txt", 1, "Chapter One", "Rocks", "txt")
    assert tuple(page_metadata) == ("Chapter One", "Rocks")
    assert json.loads(warning_value) == []
