"""Shared contracts and helpers for all document loaders."""

from abc import ABC, abstractmethod
from hashlib import sha256
from pathlib import Path

from app.core.exceptions import DocumentLoadError
from app.document_loader.models import DocumentMetadata, LoadedDocument, SourceType


class BaseDocumentLoader(ABC):
    """Abstract adapter that converts one supported file into normalized pages."""

    source_type: SourceType

    @abstractmethod
    def load(self, path: Path) -> LoadedDocument:
        """Extract source text, native metadata, and logical page context."""

    def _validate_path(self, path: Path) -> None:
        """Ensure the supplied source path is an existing regular file."""
        if not path.is_file():
            raise DocumentLoadError(f"Document does not exist or is not a file: {path}")

    def _build_metadata(
        self, path: Path, native_metadata: dict[str, str] | None = None
    ) -> DocumentMetadata:
        """Create a file metadata record while streaming the checksum calculation."""
        digest = sha256()
        with path.open("rb") as source_file:
            for block in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(block)
        return DocumentMetadata.from_path(
            path=path,
            source_type=self.source_type,
            sha256=digest.hexdigest(),
            native_metadata=native_metadata,
        )

    @staticmethod
    def _stringify_metadata(values: dict[str, object]) -> dict[str, str]:
        """Keep native library metadata safe for persistence and JSON serialization."""
        return {key: str(value) for key, value in values.items() if value not in (None, "")}
