"""SQLite FTS5 keyword search over the ingestion pipeline's chunk index."""

import json
import re
import sqlite3

from app.core.logging import get_logger
from app.database.sqlite import SQLiteDatabase
from app.retrieval.models import KeywordSearchResult

logger = get_logger(__name__)
_QUERY_TOKEN = re.compile(r"[\w-]{2,}", re.UNICODE)


class SQLiteKeywordSearcher:
    """Perform portable full-text keyword search without coupling to vector search."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self._database = database

    def search(self, query: str, limit: int) -> list[KeywordSearchResult]:
        """Return BM25-ranked matches, including complete chunk provenance metadata."""
        tokens = _QUERY_TOKEN.findall(query.lower())
        if not tokens or limit < 1:
            return []
        match_expression = " OR ".join(f'"{token}"' for token in tokens)
        sql = """
            SELECT c.id, c.document_id, c.content,
                   cm.document_name, cm.page_number, cm.chapter, cm.section,
                   cm.source_type, cm.metadata_json,
                   -bm25(chunk_keyword_index) AS bm25_score
            FROM chunk_keyword_index
            INNER JOIN document_chunks AS c ON c.id = chunk_keyword_index.chunk_id
            INNER JOIN chunk_metadata AS cm ON cm.chunk_id = c.id
            WHERE chunk_keyword_index MATCH ?
            ORDER BY bm25(chunk_keyword_index)
            LIMIT ?
        """
        try:
            with self._database.connection() as connection:
                rows = connection.execute(sql, (match_expression, limit)).fetchall()
        except sqlite3.Error as error:
            logger.warning("Keyword search unavailable", exc_info=error)
            return []

        return [
            KeywordSearchResult(
                chunk_id=row["id"],
                document_id=row["document_id"],
                content=row["content"],
                book_name=row["document_name"],
                page_number=row["page_number"],
                chapter=row["chapter"],
                section=row["section"],
                source_type=row["source_type"],
                keyword_score=1.0 / (1.0 + max(float(row["bm25_score"]), 0.0)),
                metadata=json.loads(row["metadata_json"]),
            )
            for row in rows
        ]
