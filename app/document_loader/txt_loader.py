"""Plain-text loader with form-feed page support and Markdown heading detection."""

import re
from pathlib import Path

from app.core.exceptions import DocumentLoadError
from app.document_loader.base import BaseDocumentLoader
from app.document_loader.models import LoadedDocument, LoadedPage, SourceType
from app.document_loader.outline import OutlineTracker

_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


class TXTDocumentLoader(BaseDocumentLoader):
    """Read UTF-8 text while preserving form-feed logical pages and headings."""

    source_type = SourceType.TXT

    def load(self, path: Path) -> LoadedDocument:
        """Extract text into pages split by form-feed characters when present."""
        self._validate_path(path)
        try:
            content = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as error:
            raise DocumentLoadError(f"Unable to read UTF-8 text from {path.name}.") from error

        tracker = OutlineTracker()
        pages: list[LoadedPage] = []
        for page_number, page_text in enumerate(content.split("\f"), start=1):
            for line in page_text.splitlines():
                match = _MARKDOWN_HEADING.match(line.strip())
                if match:
                    tracker.update_from_heading(match.group(2), level=len(match.group(1)))
            pages.append(
                LoadedPage(
                    page_number=page_number,
                    text=page_text.strip(),
                    chapter=tracker.chapter,
                    section=tracker.section,
                    metadata={"pagination": "form_feed" if "\f" in content else "single_page"},
                )
            )
        return LoadedDocument(metadata=self._build_metadata(path), pages=pages)
