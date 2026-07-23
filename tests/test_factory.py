"""Tests for supported-format routing and clear boundary errors."""

import pytest

from app.core.exceptions import UnsupportedDocumentTypeError
from app.document_loader.factory import DocumentLoaderFactory
from app.document_loader.txt_loader import TXTDocumentLoader


def test_factory_returns_the_matching_loader_for_txt(tmp_path):
    """TXT files should use the text loader without loading optional packages."""
    assert isinstance(DocumentLoaderFactory.create(tmp_path / "notes.TXT"), TXTDocumentLoader)


def test_factory_rejects_an_unsupported_extension(tmp_path):
    """Unsupported sources should fail before an extraction attempt occurs."""
    with pytest.raises(UnsupportedDocumentTypeError, match="Supported types"):
        DocumentLoaderFactory.create(tmp_path / "notes.xlsx")
