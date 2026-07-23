"""Unit tests for SQLite FTS5 keyword retrieval and provenance metadata."""

from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.document_loader.service import DocumentIngestionService
from app.retrieval.keyword import SQLiteKeywordSearcher


def test_keyword_search_returns_content_with_book_page_and_chapter(tmp_path):
    """FTS5 matches must retain all source fields required for a grounded response."""
    source = tmp_path / "mineralogy.txt"
    source.write_text("# Mineralogy\n## Quartz\nQuartz is silicon dioxide with formula SiO2.")
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'keyword.db'}",
        log_dir=tmp_path / "logs",
        ingestion_chunk_size=200,
        ingestion_chunk_overlap=20,
    )
    database = SQLiteDatabase(settings.database_url)
    database.initialize()
    DocumentIngestionService(settings=settings).ingest(source)

    results = SQLiteKeywordSearcher(database).search("quartz formula", limit=1)

    assert len(results) == 1
    assert results[0].book_name == "mineralogy.txt"
    assert results[0].page_number == 1
    assert results[0].chapter == "Mineralogy"
    assert results[0].keyword_score > 0
