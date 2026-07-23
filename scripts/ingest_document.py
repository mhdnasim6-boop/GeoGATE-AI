"""CLI example for the document ingestion pipeline.

Run from the project root:
    python -m scripts.ingest_document path/to/lecture.pdf
"""

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.database.sqlite import SQLiteDatabase
from app.document_loader.service import DocumentIngestionService


def main() -> None:
    """Ingest a local document and print an operation summary as JSON."""
    parser = argparse.ArgumentParser(description="Ingest a PDF, PPTX, DOCX, or TXT document.")
    parser.add_argument("source", type=Path, help="Path to the source document")
    arguments = parser.parse_args()

    settings = get_settings()
    database = SQLiteDatabase(settings.database_url)
    database.initialize()
    result = DocumentIngestionService(settings=settings).ingest(arguments.source)
    print(json.dumps(result.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
