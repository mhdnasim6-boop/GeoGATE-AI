"""Factory for routing supported source files to their loaders."""

from pathlib import Path

from app.core.exceptions import UnsupportedDocumentTypeError
from app.document_loader.base import BaseDocumentLoader
from app.document_loader.docx_loader import DOCXDocumentLoader
from app.document_loader.models import SourceType
from app.document_loader.pdf_loader import PDFDocumentLoader
from app.document_loader.pptx_loader import PPTXDocumentLoader
from app.document_loader.txt_loader import TXTDocumentLoader


class DocumentLoaderFactory:
    """Resolve extension-based file support in one reusable location."""

    _loaders: dict[SourceType, type[BaseDocumentLoader]] = {
        SourceType.PDF: PDFDocumentLoader,
        SourceType.PPTX: PPTXDocumentLoader,
        SourceType.DOCX: DOCXDocumentLoader,
        SourceType.TXT: TXTDocumentLoader,
    }

    @classmethod
    def create(cls, path: Path) -> BaseDocumentLoader:
        """Return the appropriate loader or explain the supported alternatives."""
        try:
            source_type = SourceType(path.suffix.lower().lstrip("."))
        except ValueError as error:
            supported = ", ".join(f".{item.value}" for item in SourceType)
            raise UnsupportedDocumentTypeError(
                f"Unsupported document type '{path.suffix or '(none)'}'. Supported types: {supported}."
            ) from error
        return cls._loaders[source_type]()
