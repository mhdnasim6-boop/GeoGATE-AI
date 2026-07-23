"""High-level orchestration for the document ingestion pipeline."""

from pathlib import Path

from app.core.config import Settings, get_settings
from app.database.sqlite import SQLiteDatabase
from app.document_loader.chunking import ChunkingConfig, TextChunker
from app.document_loader.factory import DocumentLoaderFactory
from app.document_loader.models import IngestionResult
from app.document_loader.preprocessing import TextPreprocessor
from app.document_loader.repository import IngestionRepository


class DocumentIngestionService:
    """Coordinate loading, cleanup, chunking, and persistence without retrieval behavior."""

    def __init__(
        self,
        repository: IngestionRepository | None = None,
        preprocessor: TextPreprocessor | None = None,
        chunker: TextChunker | None = None,
        settings: Settings | None = None,
    ) -> None:
        active_settings = settings or get_settings()
        if repository is None:
            database = SQLiteDatabase(active_settings.database_url)
            database.initialize()
            self._repository = IngestionRepository(database)
        else:
            self._repository = repository
        self._preprocessor = preprocessor or TextPreprocessor()
        self._chunker = chunker or TextChunker(
            ChunkingConfig(
                chunk_size=active_settings.ingestion_chunk_size,
                chunk_overlap=active_settings.ingestion_chunk_overlap,
            )
        )

    def ingest(self, source_path: str | Path) -> IngestionResult:
        """Ingest one supported local file and return an auditable operation summary."""
        path = Path(source_path)
        loader = DocumentLoaderFactory.create(path)
        document = loader.load(path)
        for page in document.pages:
            page.text = self._preprocessor.clean(page.text)
        chunks = self._chunker.chunk_document(document)
        self._repository.save(document, chunks)
        return IngestionResult(
            document_id=document.metadata.document_id,
            document_name=document.metadata.document_name,
            source_type=document.metadata.source_type,
            pages_processed=len(document.pages),
            chunks_created=len(chunks),
            extraction_warnings=document.extraction_warnings,
        )
