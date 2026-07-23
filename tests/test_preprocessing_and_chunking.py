"""Unit tests for normalization and page-aware text chunking."""

from app.document_loader.chunking import ChunkingConfig, TextChunker
from app.document_loader.models import DocumentMetadata, LoadedDocument, LoadedPage, SourceType
from app.document_loader.preprocessing import TextPreprocessor


def test_preprocessor_normalizes_whitespace_without_removing_paragraphs():
    """Horizontal whitespace should normalize while one paragraph boundary survives."""
    cleaned = TextPreprocessor().clean("Mineral\u00a0\u00a0data\r\n\r\n\r\n\tCrystal")
    assert cleaned == "Mineral data\n\nCrystal"


def test_chunker_keeps_required_metadata_and_page_boundary():
    """Chunks must have complete metadata and never mix two source pages."""
    document = LoadedDocument(
        metadata=DocumentMetadata(
            document_id="document-1",
            document_name="notes.txt",
            source_path="/tmp/notes.txt",
            source_type=SourceType.TXT,
            file_size_bytes=1,
            sha256="a" * 64,
        ),
        pages=[
            LoadedPage(
                page_number=1,
                chapter="Chapter 1",
                section="Minerals",
                text="Sentence one. Sentence two. Sentence three. Sentence four.",
            ),
            LoadedPage(page_number=2, text="A distinct second-page paragraph."),
        ],
    )
    chunks = TextChunker(ChunkingConfig(chunk_size=200, chunk_overlap=20)).chunk_document(document)

    assert [chunk.page_number for chunk in chunks] == [1, 2]
    assert chunks[0].document_name == "notes.txt"
    assert chunks[0].chapter == "Chapter 1"
    assert chunks[0].section == "Minerals"
    assert chunks[0].source_type is SourceType.TXT
