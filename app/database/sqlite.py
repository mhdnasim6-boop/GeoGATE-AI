"""SQLite database bootstrap and connection factory."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.core.constants import SQLITE_URL_PREFIX
from app.core.exceptions import DatabaseInitializationError
from app.core.logging import get_logger

logger = get_logger(__name__)


class SQLiteDatabase:
    """Own SQLite setup while exposing short-lived transactional connections."""

    def __init__(self, database_url: str) -> None:
        self._database_path = self._parse_database_url(database_url)

    @staticmethod
    def _parse_database_url(database_url: str) -> Path:
        """Translate the intentionally limited SQLite URL form into a path."""
        if not database_url.startswith(SQLITE_URL_PREFIX):
            raise ValueError("Only sqlite:/// database URLs are supported in this milestone.")
        return Path(database_url.removeprefix(SQLITE_URL_PREFIX))

    def initialize(self) -> None:
        """Create the database file and foundational metadata table idempotently."""
        try:
            self._database_path.parent.mkdir(parents=True, exist_ok=True)
            with self.connection() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS application_metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ingested_documents (
                        id TEXT PRIMARY KEY,
                        source_path TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        file_hash TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL,
                        page_count INTEGER NOT NULL,
                        chunk_count INTEGER NOT NULL,
                        ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS document_metadata (
                        document_id TEXT NOT NULL,
                        metadata_key TEXT NOT NULL,
                        metadata_value TEXT NOT NULL,
                        PRIMARY KEY (document_id, metadata_key),
                        FOREIGN KEY (document_id) REFERENCES ingested_documents(id) ON DELETE CASCADE
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS document_page_metadata (
                        document_id TEXT NOT NULL,
                        page_number INTEGER NOT NULL,
                        chapter TEXT NOT NULL,
                        section TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        PRIMARY KEY (document_id, page_number),
                        FOREIGN KEY (document_id) REFERENCES ingested_documents(id) ON DELETE CASCADE
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS document_figures (
                        id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        page_number INTEGER NOT NULL,
                        figure_path TEXT NOT NULL,
                        FOREIGN KEY (document_id) REFERENCES ingested_documents(id) ON DELETE CASCADE
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        FOREIGN KEY (document_id) REFERENCES ingested_documents(id) ON DELETE CASCADE,
                        UNIQUE (document_id, chunk_index)
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunk_metadata (
                        chunk_id TEXT PRIMARY KEY,
                        document_name TEXT NOT NULL,
                        page_number INTEGER NOT NULL,
                        chapter TEXT NOT NULL,
                        section TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        FOREIGN KEY (chunk_id) REFERENCES document_chunks(id) ON DELETE CASCADE
                    )
                    """
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON document_chunks(document_id)"
                )
                connection.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunk_keyword_index
                    USING fts5(chunk_id UNINDEXED, document_id UNINDEXED, content, tokenize='porter unicode61')
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversation_messages (
                        id TEXT PRIMARY KEY,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                        content TEXT NOT NULL,
                        confidence_score REAL,
                        sources_json TEXT NOT NULL DEFAULT '[]',
                        diagrams_json TEXT NOT NULL DEFAULT '[]',
                        figures_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS quiz_results (
                        id TEXT PRIMARY KEY,
                        topic TEXT NOT NULL,
                        score INTEGER NOT NULL,
                        total_questions INTEGER NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON conversation_messages(conversation_id, created_at)"
                )
                connection.commit()
            logger.info("SQLite database initialized", extra={"database_path": str(self._database_path)})
        except sqlite3.Error as error:
            raise DatabaseInitializationError("Could not initialize SQLite database.") from error

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection and always close it after use."""
        connection = sqlite3.connect(self._database_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()
