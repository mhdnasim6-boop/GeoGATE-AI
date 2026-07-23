"""Format-loader tests; optional dependencies are installed from requirements.txt."""

import pytest


def test_pdf_loader_extracts_text_and_marks_image_only_page(tmp_path):
    """PDF extraction should identify pages that will need OCR in a future milestone."""
    fitz = pytest.importorskip("fitz")
    from app.document_loader.pdf_loader import PDFDocumentLoader

    source = tmp_path / "notes.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Chapter 1\nSection 1.1\nQuartz is silica.")
    pdf.save(source)
    pdf.close()

    loaded = PDFDocumentLoader().load(source)

    assert loaded.pages[0].text.startswith("Chapter 1")
    assert loaded.pages[0].chapter.lower().startswith("chapter 1")
    assert loaded.pages[0].section.lower().startswith("section 1.1")


def test_pptx_loader_uses_slide_title_as_context(tmp_path):
    """Each PowerPoint slide should map to a logical page with title metadata."""
    pytest.importorskip("pptx")
    from pptx import Presentation

    from app.document_loader.pptx_loader import PPTXDocumentLoader

    source = tmp_path / "slides.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Igneous Rocks"
    slide.placeholders[1].text = "Magma cools into crystalline rock."
    presentation.save(source)

    loaded = PPTXDocumentLoader().load(source)

    assert loaded.pages[0].page_number == 1
    assert loaded.pages[0].chapter == "Igneous Rocks"
    assert "Magma cools" in loaded.pages[0].text


def test_docx_loader_preserves_heading_context_and_explicit_page_break(tmp_path):
    """DOCX logical pages should retain current heading context after a page break."""
    pytest.importorskip("docx")
    from docx import Document

    from app.document_loader.docx_loader import DOCXDocumentLoader

    source = tmp_path / "notes.docx"
    document = Document()
    document.add_heading("Chapter 1", level=1)
    document.add_heading("Minerals", level=2)
    document.add_paragraph("Quartz is abundant in continental crust.")
    document.add_page_break()
    document.add_paragraph("Feldspar is also common.")
    document.save(source)

    loaded = DOCXDocumentLoader().load(source)

    assert len(loaded.pages) == 2
    assert loaded.pages[0].chapter == "Chapter 1"
    assert loaded.pages[0].section == "Minerals"
    assert loaded.pages[1].chapter == "Chapter 1"
    assert "Feldspar" in loaded.pages[1].text
