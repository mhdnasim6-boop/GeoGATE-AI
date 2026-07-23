"""Domain models for the GATE tutor."""

from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field


class MCQOption(BaseModel):
    """An option for a multiple choice question."""
    
    text: str
    is_correct: bool
    explanation: str


class MCQ(BaseModel):
    """A multiple choice question."""
    
    question: str
    options: list[MCQOption]


class Flashcard(BaseModel):
    """A flashcard for revision."""
    
    front: str
    back: str


class RevisionMaterial(BaseModel):
    """Chapter summary and revision notes."""
    
    summary: str
    important_points: list[str]
    common_questions: list[str]


class QuizResult(BaseModel):
    """Result of a quiz session."""
    
    result_id: str = Field(default_factory=lambda: str(uuid4()))
    topic: str
    score: int
    total_questions: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
