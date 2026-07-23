"""Tests for the auto-indexer service."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch

from app.services.indexer import IndexerService
from app.core.config import Settings
from app.document_loader.models import IngestionResult

def test_indexer_skips_missing_dir(tmp_path):
    """It should gracefully handle a missing resources directory."""
    settings = Settings(resources_dir=tmp_path / "does_not_exist")
    indexer = IndexerService(Mock(), Mock(), Mock(), settings)
    
    results = indexer.run_auto_indexer()
    assert results == {"ingested": 0, "skipped": 0, "failed": 0}

def test_indexer_processes_new_files(tmp_path):
    """It should discover, ingest, and embed valid files."""
    resources = tmp_path / "resources"
    resources.mkdir()
    (resources / "test.txt").write_text("Geology is fun.")
    
    settings = Settings(resources_dir=resources)
    
    repo_mock = Mock()
    repo_mock.get_indexed_document_hashes.return_value = {}
    
    ingestion_mock = Mock()
    ingestion_mock.ingest.return_value = IngestionResult(
        document_id="doc1", document_name="test.txt", source_type="txt", pages_processed=1, chunks_created=1, extraction_warnings=[]
    )
    
    embed_mock = Mock()
    
    indexer = IndexerService(repo_mock, ingestion_mock, embed_mock, settings)
    results = indexer.run_auto_indexer()
    
    assert results["ingested"] == 1
    assert results["skipped"] == 0
    assert results["failed"] == 0
    
    ingestion_mock.ingest.assert_called_once_with(resources / "test.txt")
    embed_mock.index_document.assert_called_once_with("doc1")
