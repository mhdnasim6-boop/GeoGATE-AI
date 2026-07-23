"""python-pptx-backed extractor that treats each slide as a logical page."""

from pathlib import Path
from typing import Iterator

from app.core.exceptions import DocumentLoadError
from app.document_loader.base import BaseDocumentLoader
from app.document_loader.models import LoadedDocument, LoadedPage, SourceType


class PPTXDocumentLoader(BaseDocumentLoader):
    """Extract visible text and presentation properties from PowerPoint files."""

    source_type = SourceType.PPTX

    def load(self, path: Path) -> LoadedDocument:
        """Return one logical page per slide, with title-derived hierarchy."""
        self._validate_path(path)
        try:
            from pptx import Presentation
        except ImportError as error:
            raise DocumentLoadError("python-pptx is required to ingest PPTX files.") from error

        try:
            presentation = Presentation(path)
            core = presentation.core_properties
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
            pages: list[LoadedPage] = []
            for slide_number, slide in enumerate(presentation.slides, start=1):
                text_blocks = list(self._extract_text_blocks(slide.shapes))
                title = text_blocks[0] if text_blocks else f"Slide {slide_number}"
                pages.append(
                    LoadedPage(
                        page_number=slide_number,
                        text="\n\n".join(text_blocks),
                        chapter=title,
                        section=f"Slide {slide_number}",
                        metadata={"slide_number": slide_number, "slide_title": title},
                    )
                )
            return LoadedDocument(metadata=self._build_metadata(path, native_metadata), pages=pages)
        except (OSError, ValueError, KeyError) as error:
            raise DocumentLoadError(f"Unable to extract presentation content from {path.name}.") from error

    def _extract_text_blocks(self, shapes: object) -> Iterator[str]:
        """Yield text from text boxes, groups, and table cells in display order."""
        for shape in shapes:  # type: ignore[union-attr]
            if getattr(shape, "has_text_frame", False):
                text = "\n".join(paragraph.text.strip() for paragraph in shape.text_frame.paragraphs)
                if text.strip():
                    yield text.strip()
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        yield " | ".join(cells)
            if hasattr(shape, "shapes"):
                yield from self._extract_text_blocks(shape.shapes)
