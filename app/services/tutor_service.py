"""Service for orchestrating GATE tutor logic (quizzes, flashcards, revision)."""

import json
import re
import sqlite3
from typing import Any

from app.core.exceptions import GeoGATEError
from app.database.sqlite import SQLiteDatabase
from app.models.tutor import MCQ, Flashcard, RevisionMaterial, QuizResult, MCQOption
from app.prompts.tutor import (
    MCQ_GENERATION_PROMPT,
    FLASHCARD_GENERATION_PROMPT,
    REVISION_GENERATION_PROMPT,
)
from app.rag.llm import LLMClient
from app.retrieval.hybrid import HybridRetriever


class TutorService:
    """Service to handle tutor functionality like quizzes, flashcards, and tracking."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: LLMClient,
        database: SQLiteDatabase,
    ) -> None:
        self._retriever = retriever
        self._llm_client = llm_client
        self._database = database

    def generate_quiz(self, topic: str, num_questions: int = 5) -> list[MCQ]:
        """Generate multiple choice questions based on retrieved context."""
        context_str = self._get_context_string(topic)
        prompt = MCQ_GENERATION_PROMPT.format(topic=topic, num_questions=num_questions, context=context_str)
        response = self._llm_client.generate(prompt)
        data = self._parse_json_response(response)
        
        # In case the LLM (like SafeFallbackLLM) doesn't return JSON, fallback
        if not data:
            return self._mock_mcqs()
            
        try:
            return [MCQ.model_validate(item) for item in data]
        except Exception:
            return self._mock_mcqs()

    def generate_flashcards(self, topic: str) -> list[Flashcard]:
        """Generate flashcards based on retrieved context."""
        context_str = self._get_context_string(topic)
        prompt = FLASHCARD_GENERATION_PROMPT.format(topic=topic, context=context_str)
        response = self._llm_client.generate(prompt)
        data = self._parse_json_response(response)
        
        if not data:
            return self._mock_flashcards()
            
        try:
            return [Flashcard.model_validate(item) for item in data]
        except Exception:
            return self._mock_flashcards()

    def generate_revision(self, topic: str) -> RevisionMaterial:
        """Generate chapter summaries and important points."""
        context_str = self._get_context_string(topic)
        prompt = REVISION_GENERATION_PROMPT.format(topic=topic, context=context_str)
        response = self._llm_client.generate(prompt)
        data = self._parse_json_response(response)
        
        if not data:
            return self._mock_revision()
            
        try:
            return RevisionMaterial.model_validate(data)
        except Exception:
            return self._mock_revision()

    def record_quiz_score(self, topic: str, score: int, total_questions: int) -> None:
        """Save a quiz result to the database."""
        result = QuizResult(topic=topic, score=score, total_questions=total_questions)
        try:
            with self._database.connection() as connection, connection:
                connection.execute(
                    """
                    INSERT INTO quiz_results (id, topic, score, total_questions, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (result.result_id, result.topic, result.score, result.total_questions, result.created_at.isoformat())
                )
        except sqlite3.Error as error:
            raise GeoGATEError("Failed to record quiz score.") from error

    def get_progress(self) -> list[QuizResult]:
        """Fetch all quiz results to show progress."""
        try:
            with self._database.connection() as connection:
                rows = connection.execute(
                    "SELECT id, topic, score, total_questions, created_at FROM quiz_results ORDER BY created_at DESC"
                ).fetchall()
            return [
                QuizResult(
                    result_id=row["id"],
                    topic=row["topic"],
                    score=row["score"],
                    total_questions=row["total_questions"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]
        except sqlite3.Error as error:
            raise GeoGATEError("Failed to retrieve progress.") from error

    def _get_context_string(self, topic: str) -> str:
        chunks = self._retriever.retrieve(topic, top_k=10)
        return "\n\n".join([chunk.content for chunk in chunks]) or "No study material found."

    def _parse_json_response(self, text: str) -> Any:
        """Extract and parse JSON from the LLM response."""
        try:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
            if match:
                return json.loads(match.group(1))
            return json.loads(text)
        except Exception:
            return None

    def _mock_mcqs(self) -> list[MCQ]:
        """Fallback mock for SafeFallbackLLM development environment."""
        return [
            MCQ(
                question="What is the most common intrusive igneous rock?",
                options=[
                    MCQOption(text="Basalt", is_correct=False, explanation="Basalt is extrusive."),
                    MCQOption(text="Granite", is_correct=True, explanation="Granite forms from slowly cooling magma deep underground."),
                    MCQOption(text="Pumice", is_correct=False, explanation="Pumice is highly vesicular extrusive rock."),
                    MCQOption(text="Obsidian", is_correct=False, explanation="Obsidian is volcanic glass.")
                ]
            )
        ]

    def _mock_flashcards(self) -> list[Flashcard]:
        return [
            Flashcard(front="What is Lithification?", back="The process by which sediment is compacted into solid rock.")
        ]
        
    def _mock_revision(self) -> RevisionMaterial:
        return RevisionMaterial(
            summary="Study materials are currently being indexed. This is a fallback revision summary.",
            important_points=["Ensure you upload a textbook.", "Run indexing."],
            common_questions=["What is geology?"]
        )
