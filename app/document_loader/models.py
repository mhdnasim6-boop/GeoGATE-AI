"""Typed domain models for the document ingestion boundary."""

from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field


class SourceType(StrEnum):
    """File formats accepted by the ingestion pipeline."""

    PDF = "pdf"
    PPTX = "pptx"
    DOCX = "docx"
    TXT = "txt"


class DocumentMetadata(BaseModel):
    """File-level metadata retained independently from extracted text."""

    document_id: str = Field(default_factory=lambda: str(uuid4()))
    document_name: str
    source_path: str
    source_type: SourceType
    file_size_bytes: int = Field(ge=0)
    sha256: str
    native_metadata: dict[str, str] = Field(default_factory=dict)
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def from_path(
        cls,
        path: Path,
        source_type: SourceType,
        sha256: str,
        native_metadata: dict[str, str] | None = None,
    ) -> "DocumentMetadata":
        """Build stable file metadata from a local source file."""
        return cls(
            document_name=path.name,
            source_path=str(path.resolve()),
            source_type=source_type,
            file_size_bytes=path.stat().st_size,
            sha256=sha256,
            native_metadata=native_metadata or {},
        )


class LoadedPage(BaseModel):
    """Text and context extracted from one logical source page or slide."""

    page_number: int = Field(ge=1)
    text: str = ""
    chapter: str = "Unspecified"
    section: str = "Unspecified"
    metadata: dict[str, str | bool | int] = Field(default_factory=dict)
    figures: list[str] = Field(default_factory=list)


class LoadedDocument(BaseModel):
    """Normalized representation emitted by every document loader."""

    metadata: DocumentMetadata
    pages: list[LoadedPage] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """A page-bounded, metadata-complete unit prepared for future indexing."""

    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    document_id: str
    document_name: str
    page_number: int = Field(ge=1)
    chapter: str = "Unspecified"
    section: str = "Unspecified"
    source_type: SourceType
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    metadata: dict[str, str | bool | int] = Field(default_factory=dict)


class IngestionResult(BaseModel):
    """Summary of one completed local ingestion operation."""

    document_id: str
    document_name: str
    source_type: SourceType
    pages_processed: int
    chunks_created: int
    extraction_warnings: list[str] = Field(default_factory=list)
