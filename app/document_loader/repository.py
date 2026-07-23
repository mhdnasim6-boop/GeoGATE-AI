"""SQLite persistence for extracted text and metadata in separate tables."""

import json
import sqlite3
from uuid import uuid4

from app.core.exceptions import IngestionPersistenceError
from app.core.logging import get_logger
from app.database.sqlite import SQLiteDatabase
from app.document_loader.models import DocumentChunk, LoadedDocument, SourceType

logger = get_logger(__name__)


class IngestionRepository:
    """Persist document text, document metadata, and chunk metadata independently."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self._database = database

    def save(self, document: LoadedDocument, chunks: list[DocumentChunk]) -> None:
        """Store one document atomically, replacing a prior record with the same ID."""
        metadata = document.metadata
        metadata_entries = {
            **metadata.native_metadata,
            "document_name": metadata.document_name,
            "extraction_warnings": document.extraction_warnings,
            "ingested_at": metadata.ingested_at.isoformat(),
        }
        try:
            with self._database.connection() as connection, connection:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("DELETE FROM ingested_documents WHERE id = ?", (metadata.document_id,))
                connection.execute(
                    "DELETE FROM chunk_keyword_index WHERE document_id = ?", (metadata.document_id,)
                )
                connection.execute(
                    """
                    INSERT INTO ingested_documents
                    (id, source_path, source_type, file_hash, file_size_bytes, page_count, chunk_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        metadata.document_id,
                        metadata.source_path,
                        metadata.source_type.value,
                        metadata.sha256,
                        metadata.file_size_bytes,
                        len(document.pages),
                        len(chunks),
                    ),
                )
                connection.executemany(
                    """
                    INSERT INTO document_metadata (document_id, metadata_key, metadata_value)
                    VALUES (?, ?, ?)
                    """,
                    [
                        (metadata.document_id, key, json.dumps(value, ensure_ascii=False))
                        for key, value in metadata_entries.items()
                    ],
                )
                connection.executemany(
                    """
                    INSERT INTO document_page_metadata
                    (document_id, page_number, chapter, section, metadata_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            metadata.document_id,
                            page.page_number,
                            page.chapter,
                            page.section,
                            json.dumps(page.metadata, ensure_ascii=False),
                        )
                        for page in document.pages
                    ],
                )
                connection.executemany(
                    """
                    INSERT INTO document_chunks (id, document_id, chunk_index, content)
                    VALUES (?, ?, ?, ?)
                    """,
                    [(chunk.chunk_id, chunk.document_id, chunk.chunk_index, chunk.content) for chunk in chunks],
                )
                connection.executemany(
                    """
                    INSERT INTO chunk_keyword_index (chunk_id, document_id, content)
                    VALUES (?, ?, ?)
                    """,
                    [(chunk.chunk_id, chunk.document_id, chunk.content) for chunk in chunks],
                )
                connection.executemany(
                    """
                    INSERT INTO chunk_metadata
                    (chunk_id, document_name, page_number, chapter, section, source_type, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.document_name,
                            chunk.page_number,
                            chunk.chapter,
                            chunk.section,
                            chunk.source_type.value,
                            json.dumps(chunk.metadata, ensure_ascii=False),
                        )
                        for chunk in chunks
                    ],
                )
                
                figure_rows = []
                for page in document.pages:
                    for figure_path in page.figures:
                        figure_rows.append((str(uuid4()), metadata.document_id, page.page_number, figure_path))
                
                connection.executemany(
                    """
                    INSERT INTO document_figures (id, document_id, page_number, figure_path)
                    VALUES (?, ?, ?, ?)
                    """,
                    figure_rows,
                )
            logger.info("Document ingestion persisted", extra={"document_id": metadata.document_id})
        except sqlite3.Error as error:
            raise IngestionPersistenceError("Could not persist the ingested document.") from error

    def get_chunks(self, document_id: str | None = None) -> list[DocumentChunk]:
        """Return stored chunks with their metadata reconstructed from normalized tables."""
        query = """
            SELECT c.id, c.document_id, c.chunk_index, c.content,
                   cm.document_name, cm.page_number, cm.chapter, cm.section,
                   cm.source_type, cm.metadata_json
            FROM document_chunks AS c
            INNER JOIN chunk_metadata AS cm ON cm.chunk_id = c.id
        """
        parameters: tuple[str, ...] = ()
        if document_id is not None:
            query += " WHERE c.document_id = ?"
            parameters = (document_id,)
        query += " ORDER BY c.document_id, c.chunk_index"
        try:
            with self._database.connection() as connection:
                rows = connection.execute(query, parameters).fetchall()
        except sqlite3.Error as error:
            raise IngestionPersistenceError("Could not read stored ingestion chunks.") from error

        return [
            DocumentChunk(
                chunk_id=row["id"],
                document_id=row["document_id"],
                document_name=row["document_name"],
                page_number=row["page_number"],
                chapter=row["chapter"],
                section=row["section"],
                source_type=SourceType(row["source_type"]),
                chunk_index=row["chunk_index"],
                content=row["content"],
                metadata=json.loads(row["metadata_json"]),
            )
            for row in rows
        ]

    def get_figures(self, document_name: str, page_number: int) -> list[str]:
        """Retrieve figure paths for a specific document and page."""
        query = """
            SELECT f.figure_path
            FROM document_figures AS f
            INNER JOIN document_metadata AS m ON f.document_id = m.document_id
            WHERE m.metadata_key = 'document_name' 
              AND m.metadata_value = ? 
              AND f.page_number = ?
        """
        try:
            with self._database.connection() as connection:
                name_json = json.dumps(document_name, ensure_ascii=False)
                rows = connection.execute(query, (name_json, page_number)).fetchall()
                return [row["figure_path"] for row in rows]
        except sqlite3.Error as error:
            logger.error("Could not read document figures.", exc_info=error)
            return []

    def get_indexed_document_hashes(self) -> dict[str, str]:
        """Return a mapping of document names to their file hashes to detect modifications."""
        query = """
            SELECT m.metadata_value as name_json, d.file_hash 
            FROM ingested_documents d
            JOIN document_metadata m ON d.id = m.document_id
            WHERE m.metadata_key = 'document_name'
        """
        try:
            with self._database.connection() as connection:
                rows = connection.execute(query).fetchall()
                return {json.loads(row["name_json"]): row["file_hash"] for row in rows}
        except sqlite3.Error as error:
            logger.error("Could not fetch indexed document hashes.", exc_info=error)
            return {}

