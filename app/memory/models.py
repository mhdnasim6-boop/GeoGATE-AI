"""Persistent conversation and source-citation models."""

from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field


class MessageRole(StrEnum):
    """The two roles stored in a study conversation."""

    USER = "user"
    ASSISTANT = "assistant"


class SourceCitation(BaseModel):
    """Minimal source data displayed with a persisted assistant answer."""

    book_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chapter: str = Field(min_length=1)
    section: str = "Unspecified"
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    content: str = ""


class Conversation(BaseModel):
    """A durable container for messages belonging to one learner session."""

    conversation_id: str = Field(default_factory=lambda: str(uuid4()))
    title: str = "New geology conversation"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ConversationMessage(BaseModel):
    """A persisted user question or grounded assistant reply."""

    message_id: str = Field(default_factory=lambda: str(uuid4()))
    conversation_id: str
    role: MessageRole
    content: str = Field(min_length=1)
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    sources: list[SourceCitation] = Field(default_factory=list)
    diagrams: list[str] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
