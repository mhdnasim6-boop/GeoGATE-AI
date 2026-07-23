"""Auto-indexing service to discover and ingest documents on startup."""

import time
import hashlib
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.document_loader.service import DocumentIngestionService
from app.embeddings.pipeline import EmbeddingPipeline
from app.document_loader.repository import IngestionRepository

logger = get_logger(__name__)

class IndexerService:
    """Recursively scans resources and triggers ingestion and embedding pipelines."""

    SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".docx", ".txt"}

    def __init__(
        self,
        repository: IngestionRepository,
        ingestion_service: DocumentIngestionService,
        embedding_pipeline: EmbeddingPipeline,
        settings: Settings | None = None,
    ) -> None:
        self._repository = repository
        self._ingestion_service = ingestion_service
        self._embedding_pipeline = embedding_pipeline
        self._settings = settings or get_settings()
        self._resources_dir = self._settings.resources_dir

    def run_auto_indexer(self) -> dict[str, int]:
        """Scan the resources directory and ingest/embed new files."""
        if not self._resources_dir.exists() or not self._resources_dir.is_dir():
            logger.info(f"Resources directory {self._resources_dir} does not exist. Skipping auto-indexing.")
            return {"ingested": 0, "skipped": 0, "failed": 0}

        results = {"ingested": 0, "skipped": 0, "failed": 0}
        indexed_hashes = self._repository.get_indexed_document_hashes()
        
        for file_path in self._resources_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                if self._is_already_indexed(file_path, indexed_hashes):
                    logger.debug(f"Skipping already indexed file: {file_path.name}")
                    results["skipped"] += 1
                    continue
                
                logger.info(f"Auto-indexing new file: {file_path.name}")
                try:
                    start_time = time.time()
                    
                    # 1. Ingest (Load, Chunk, Save to SQLite)
                    ingestion_result = self._ingestion_service.ingest(file_path)
                    
                    # 2. Embed and Index to Vector Store
                    if ingestion_result.document_id:
                        self._embedding_pipeline.index_document(ingestion_result.document_id)
                        
                    elapsed = time.time() - start_time
                    logger.info(f"Successfully indexed {file_path.name} in {elapsed:.2f}s")
                    results["ingested"] += 1
                except Exception as e:
                    logger.error(f"Failed to auto-index {file_path.name}", exc_info=e)
                    results["failed"] += 1

        return results

    def _is_already_indexed(self, file_path: Path, indexed_hashes: dict[str, str]) -> bool:
        """Check if the document filename exists and its hash matches the stored hash."""
        if file_path.name not in indexed_hashes:
            return False
            
        # Calculate current file hash
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
                
        current_hash = sha256_hash.hexdigest()
        return current_hash == indexed_hashes[file_path.name]
