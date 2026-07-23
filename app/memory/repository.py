"""SQLite repository for persistent conversation history and answer provenance."""

import json
import sqlite3

from app.core.exceptions import IngestionPersistenceError
from app.database.sqlite import SQLiteDatabase
from app.memory.models import Conversation, ConversationMessage, MessageRole, SourceCitation


class ConversationRepository:
    """Store conversations independently of Streamlit's transient session state."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self._database = database
        self._database.initialize()

    def create_conversation(self, title: str) -> Conversation:
        """Create and persist a conversation with a learner-friendly title."""
        conversation = Conversation(title=title.strip() or "New geology conversation")
        try:
            with self._database.connection() as connection, connection:
                connection.execute(
                    """
                    INSERT INTO conversations (id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        conversation.conversation_id,
                        conversation.title,
                        conversation.created_at.isoformat(),
                        conversation.updated_at.isoformat(),
                    ),
                )
        except sqlite3.Error as error:
            raise IngestionPersistenceError("Could not create a conversation.") from error
        return conversation

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        """Return one conversation if it exists."""
        try:
            with self._database.connection() as connection:
                row = connection.execute(
                    "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                    (conversation_id,),
                ).fetchone()
        except sqlite3.Error as error:
            raise IngestionPersistenceError("Could not read conversation metadata.") from error
        if row is None:
            return None
        return Conversation(
            conversation_id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_conversations(self, limit: int = 25) -> list[Conversation]:
        """Return recent conversations for future navigation surfaces."""
        try:
            with self._database.connection() as connection:
                rows = connection.execute(
                    """
                    SELECT id, title, created_at, updated_at FROM conversations
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        except sqlite3.Error as error:
            raise IngestionPersistenceError("Could not list conversations.") from error
        return [
            Conversation(
                conversation_id=row["id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def add_message(self, message: ConversationMessage) -> ConversationMessage:
        """Persist a message and its sources, then refresh the parent conversation timestamp."""
        try:
            with self._database.connection() as connection, connection:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute(
                    """
                    INSERT INTO conversation_messages
                    (id, conversation_id, role, content, confidence_score, sources_json, diagrams_json, figures_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        message.message_id,
                        message.conversation_id,
                        message.role.value,
                        message.content,
                        message.confidence_score,
                        json.dumps([source.model_dump(mode="json") for source in message.sources]),
                        json.dumps(message.diagrams),
                        json.dumps(message.figures),
                        message.created_at.isoformat(),
                    ),
                )
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (message.created_at.isoformat(), message.conversation_id),
                )
        except sqlite3.Error as error:
            raise IngestionPersistenceError("Could not persist the conversation message.") from error
        return message

    def get_messages(self, conversation_id: str, limit: int | None = None) -> list[ConversationMessage]:
        """Load messages in chronological order, optionally keeping only the newest window."""
        query = """
            SELECT id, conversation_id, role, content, confidence_score, sources_json, diagrams_json, figures_json, created_at
            FROM conversation_messages WHERE conversation_id = ?
            ORDER BY created_at ASC, rowid ASC
        """
        parameters: tuple[object, ...] = (conversation_id,)
        if limit is not None:
            query = """
                SELECT * FROM (
                    SELECT id, conversation_id, role, content, confidence_score, sources_json, diagrams_json, figures_json, created_at, rowid
                    FROM conversation_messages WHERE conversation_id = ?
                    ORDER BY created_at DESC, rowid DESC LIMIT ?
                ) ORDER BY created_at ASC, rowid ASC
            """
            parameters = (conversation_id, limit)
        try:
            with self._database.connection() as connection:
                rows = connection.execute(query, parameters).fetchall()
        except sqlite3.Error as error:
            raise IngestionPersistenceError("Could not read conversation messages.") from error
        return [self._row_to_message(row) for row in rows]

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> ConversationMessage:
        """Hydrate source JSON into strict models when reading memory back from SQLite."""
        return ConversationMessage(
            message_id=row["id"],
            conversation_id=row["conversation_id"],
            role=MessageRole(row["role"]),
            content=row["content"],
            confidence_score=row["confidence_score"],
            sources=[SourceCitation.model_validate(item) for item in json.loads(row["sources_json"])],
            diagrams=json.loads(row["diagrams_json"]),
            figures=json.loads(row["figures_json"]),
            created_at=row["created_at"],
        )
