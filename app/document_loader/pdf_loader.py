"""PyMuPDF-backed text extraction for text-based and scanned PDF files."""

from pathlib import Path

from app.core.exceptions import DocumentLoadError
from app.document_loader.base import BaseDocumentLoader
from app.document_loader.models import LoadedDocument, LoadedPage, SourceType
from app.document_loader.outline import OutlineTracker


class PDFDocumentLoader(BaseDocumentLoader):
    """Extract text and metadata from PDFs without introducing an OCR dependency."""

    source_type = SourceType.PDF

    def load(self, path: Path) -> LoadedDocument:
        """Read text per PDF page and flag image-only pages for later OCR processing."""
        self._validate_path(path)
        try:
            import fitz
        except ImportError as error:
            raise DocumentLoadError("PyMuPDF is required to ingest PDF files.") from error

        warnings: list[str] = []
        pages: list[LoadedPage] = []
        outline = OutlineTracker()
        try:
            with fitz.open(path) as pdf:
                metadata = self._build_metadata(path, self._stringify_metadata(pdf.metadata))
                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text", sort=True).strip()
                    image_list = page.get_images(full=True)
                    has_images = bool(image_list)
                    
                    figures = []
                    if has_images:
                        figures_dir = Path("data/figures") / metadata.document_id
                        figures_dir.mkdir(parents=True, exist_ok=True)
                        for img_index, img in enumerate(image_list):
                            try:
                                xref = img[0]
                                base_image = pdf.extract_image(xref)
                                if base_image:
                                    image_bytes = base_image["image"]
                                    image_ext = base_image["ext"]
                                    figure_filename = f"page_{page_number}_{img_index}.{image_ext}"
                                    figure_path = figures_dir / figure_filename
                                    figure_path.write_bytes(image_bytes)
                                    figures.append(str(figure_path))
                            except Exception:
                                pass

                    likely_scanned = not text and has_images
                    if likely_scanned:
                        warnings.append(
                            f"Page {page_number} appears image-only; no OCR engine is configured."
                        )
                    elif not text:
                        warnings.append(f"Page {page_number} contains no extractable text.")
                    outline.update_from_text(text)
                    pages.append(
                        LoadedPage(
                            page_number=page_number,
                            text=text,
                            chapter=outline.chapter,
                            section=outline.section,
                            metadata={
                                "likely_scanned": likely_scanned,
                                "has_images": has_images,
                                "has_extractable_text": bool(text),
                            },
                            figures=figures,
                        )
                    )
        except (OSError, RuntimeError) as error:
            raise DocumentLoadError(f"Unable to extract PDF content from {path.name}.") from error
        return LoadedDocument(metadata=metadata, pages=pages, extraction_warnings=warnings)
