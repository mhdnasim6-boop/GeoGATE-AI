"""python-docx-backed extractor with heading and explicit page-break support."""

from pathlib import Path

from app.core.exceptions import DocumentLoadError
from app.document_loader.base import BaseDocumentLoader
from app.document_loader.models import LoadedDocument, LoadedPage, SourceType
from app.document_loader.outline import OutlineTracker


class DOCXDocumentLoader(BaseDocumentLoader):
    """Extract paragraphs from DOCX documents into logical pages and hierarchy."""

    source_type = SourceType.DOCX

    def load(self, path: Path) -> LoadedDocument:
        """Extract text while respecting heading styles and explicit page breaks.

        Word does not store final rendered pagination reliably. Page numbers therefore
        represent logical pages delimited by explicit page breaks, beginning at one.
        """
        self._validate_path(path)
        try:
            from docx import Document
        except ImportError as error:
            raise DocumentLoadError("python-docx is required to ingest DOCX files.") from error

        try:
            document = Document(path)
            core = document.core_properties
            native_metadata = self._stringify_metadata(
                {
                    "title": core.title,
                    "subject": core.subject,
                    "author": core.author,
                    "keywords": core.keywords,
                    "created": core.created,
                    "modified": core.modified,
                }
            )
            pages = self._extract_pages(document)
            return LoadedDocument(metadata=self._build_metadata(path, native_metadata), pages=pages)
        except (OSError, ValueError, KeyError) as error:
            raise DocumentLoadError(f"Unable to extract DOCX content from {path.name}.") from error

    def _extract_pages(self, document: object) -> list[LoadedPage]:
        """Convert paragraphs to pages, retaining heading context at each boundary."""
        tracker = OutlineTracker()
        pages: list[LoadedPage] = []
        page_lines: list[str] = []

        def flush_page() -> None:
            if page_lines:
                pages.append(
                    LoadedPage(
                        page_number=len(pages) + 1,
                        text="\n\n".join(page_lines),
                        chapter=tracker.chapter,
                        section=tracker.section,
                        metadata={"pagination": "explicit_page_breaks"},
                    )
                )
                page_lines.clear()

        for paragraph in document.paragraphs:  # type: ignore[union-attr]
            text = paragraph.text.strip()
            has_page_break = self._contains_page_break(paragraph)
            if text:
                style_name = getattr(paragraph.style, "name", "")
                heading_level = self._heading_level(style_name)
                if heading_level is not None:
                    tracker.update_from_heading(text, level=heading_level)
                page_lines.append(text)
            if has_page_break:
                flush_page()
        flush_page()
        return pages

    @staticmethod
    def _heading_level(style_name: str) -> int | None:
        """Map standard Word Heading styles to a small chapter/section hierarchy."""
        normalized = style_name.strip().lower()
        if normalized.startswith("heading 1"):
            return 1
        if normalized.startswith("heading"):
            return 2
        return None

    @staticmethod
    def _contains_page_break(paragraph: object) -> bool:
        """Recognize explicit and last-rendered page break markers in paragraph XML."""
        return bool(paragraph._p.xpath(".//w:br[@w:type='page'] | .//w:lastRenderedPageBreak"))
