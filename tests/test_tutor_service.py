"""Tests for the TutorService (Quizzes, Flashcards, Revision)."""

import pytest

from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.retrieval.models import RetrievedChunk
from app.services.tutor_service import TutorService


class FakeHybridRetriever:
    def retrieve(self, query: str, top_k: int = 10):
        return [
            RetrievedChunk(
                chunk_id="1", document_id="doc1", content="Granite is intrusive.",
                book_name="Geo", page_number=1, chapter="Igneous", section="intro",
                source_type="txt", semantic_score=0.9
            )
        ]


class FakeLLMClient:
    def generate(self, prompt: str) -> str:
        if "MCQs" in prompt:
            return '''
            [
              {
                "question": "What is Granite?",
                "options": [
                  {"text": "Extrusive", "is_correct": false, "explanation": "No"},
                  {"text": "Intrusive", "is_correct": true, "explanation": "Yes"}
                ]
              }
            ]
            '''
        elif "flashcards" in prompt.lower():
            return '''
            [
              {"front": "Granite", "back": "Intrusive igneous rock"}
            ]
            '''
        elif "revision" in prompt.lower():
            return '''
            {
              "summary": "Granite summary.",
              "important_points": ["Point 1"],
              "common_questions": ["What is granite?"]
            }
            '''
        return ""


@pytest.fixture
def tutor_service(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'tutor.db'}")
    db = SQLiteDatabase(settings.database_url)
    db.initialize()
    return TutorService(FakeHybridRetriever(), FakeLLMClient(), db)


def test_generate_quiz(tutor_service):
    quiz = tutor_service.generate_quiz("Granite", num_questions=1)
    assert len(quiz) == 1
    assert quiz[0].question == "What is Granite?"
    assert len(quiz[0].options) == 2
    assert quiz[0].options[1].is_correct is True


def test_generate_flashcards(tutor_service):
    flashcards = tutor_service.generate_flashcards("Granite")
    assert len(flashcards) == 1
    assert flashcards[0].front == "Granite"


def test_generate_revision(tutor_service):
    revision = tutor_service.generate_revision("Granite")
    assert "summary" in revision.summary
    assert len(revision.important_points) == 1


def test_record_and_get_progress(tutor_service):
    tutor_service.record_quiz_score("Igneous Rocks", score=4, total_questions=5)
    progress = tutor_service.get_progress()
    assert len(progress) == 1
    assert progress[0].topic == "Igneous Rocks"
    assert progress[0].score == 4
    assert progress[0].total_questions == 5
