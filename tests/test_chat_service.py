"""Tests for persistent chat-turn orchestration and streamed response events."""

from collections.abc import Iterator
from typing import Any

from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.memory.repository import ConversationRepository
from app.rag.engine import RAGResponse, RAGStreamEvent
from app.retrieval.models import RetrievedChunk
from app.services.chat_service import ConversationService
from app.document_loader.repository import IngestionRepository


class FakeStreamingRAGEngine:
    """Record history-aware retrieval arguments and stream a deterministic grounded answer."""


    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def stream_answer(
        self,
        question: str,
        top_k: int | None = None,
        retrieval_query: str | None = None,
        conversation_history: str | None = None,
        override_chunks: list | None = None,
    ) -> Iterator[RAGStreamEvent]:
        self.calls.append(
            {
                "question": question,
                "top_k": top_k,
                "retrieval_query": retrieval_query,
                "conversation_history": conversation_history,
                "override_chunks": override_chunks,
            }
        )
        source = RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            content="Basalt forms from rapidly cooled magma.",
            book_name="igneous.pdf",
            page_number=5,
            chapter="Igneous Rocks",
            section="Basalt",
            source_type="pdf",
            semantic_score=0.88,
        )
        answer = """Basalt forms from rapidly cooled magma.

Sources

1.

Book:
igneous.pdf

Chapter:
Igneous Rocks

Page:
5

Confidence:
High"""
        yield RAGStreamEvent(event_type="token", token=answer[:24])
        yield RAGStreamEvent(event_type="token", token=answer[24:])
        yield RAGStreamEvent(
            event_type="complete",
            response=RAGResponse(
                answer=answer,
                sufficient_context=True,
                confidence_score=0.88,
                sources=[source],
            ),
        )


class FigureRepository:
    """Keep the test focused on post-answer figure lookup order."""

    def get_figures(self, book_name: str, page_number: int) -> list[str]:
        assert (book_name, page_number) == ("igneous.pdf", 5)
        return ["/tmp/igneous-page-5.png"]


def test_chat_service_streams_persists_and_uses_prior_questions_for_followups(tmp_path):
    """The service should retain history, sources, confidence, and contextual follow-up queries."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'chat.db'}",
        log_dir=tmp_path / "logs",
        conversation_memory_limit=8,
    )
    repository = ConversationRepository(SQLiteDatabase(settings.database_url))
    ingestion_repo = IngestionRepository(SQLiteDatabase(settings.database_url))
    engine = FakeStreamingRAGEngine()
    service = ConversationService(repository, engine, ingestion_repo, settings)

    first_events = list(service.stream_chat(None, "Explain granite formation."))
    conversation_id = first_events[-1].conversation_id
    follow_up_events = list(service.stream_chat(conversation_id, "What about basalt?"))

    messages = service.get_messages(conversation_id)
    final_message = follow_up_events[-1].assistant_message
    assert [message.role.value for message in messages] == ["user", "assistant", "user", "assistant"]
    assert final_message is not None
    assert final_message.confidence_score == 0.88
    assert final_message.sources[0].page_number == 5
    assert "Explain granite formation." in engine.calls[1]["retrieval_query"]
    assert "Explain granite formation." in engine.calls[1]["conversation_history"]

    chat_log = (tmp_path / "logs" / "chat_pipeline.log").read_text(encoding="utf-8")
    assert "User submits question" in chat_log
    assert "ConversationService.ask()" in chat_log
    assert "Question rewriting" in chat_log
    assert "Final UI response" in chat_log

def test_chat_service_bypasses_rag_for_greetings(tmp_path):
    """Simple greetings should bypass the RAG engine entirely."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'chat_greet.db'}",
        log_dir=tmp_path / "logs",
        conversation_memory_limit=8,
    )
    repository = ConversationRepository(SQLiteDatabase(settings.database_url))
    ingestion_repo = IngestionRepository(SQLiteDatabase(settings.database_url))
    engine = FakeStreamingRAGEngine()
    service = ConversationService(repository, engine, ingestion_repo, settings)

    events = list(service.stream_chat(None, "Hi!"))
    
    # Engine should not have been called
    assert len(engine.calls) == 0
    
    messages = service.get_messages(events[-1].conversation_id)
    assert len(messages) == 2
    assert "Hello! I am GeoGATE AI" in messages[1].content
    assert messages[1].confidence_score == 1.0


def test_chat_service_reuses_context_for_simplification_requests(tmp_path):
    """Simplification requests (e.g. 'Explain in simple words') should reuse last chunks."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'chat_simplify.db'}",
        log_dir=tmp_path / "logs",
        conversation_memory_limit=8,
    )
    repository = ConversationRepository(SQLiteDatabase(settings.database_url))
    ingestion_repo = IngestionRepository(SQLiteDatabase(settings.database_url))
    engine = FakeStreamingRAGEngine()
    service = ConversationService(repository, engine, ingestion_repo, settings)

    first_events = list(service.stream_chat(None, "Explain granite formation."))
    conversation_id = first_events[-1].conversation_id

    follow_up_events = list(service.stream_chat(conversation_id, "Explain in simple words"))
    
    assert len(engine.calls) == 2
    # The second call should have override_chunks matching first call's mock returned chunks
    assert engine.calls[1]["override_chunks"] is not None
    assert engine.calls[1]["override_chunks"][0].book_name == "igneous.pdf"
    assert engine.calls[1]["override_chunks"][0].content == "Basalt forms from rapidly cooled magma."


def test_chat_service_retains_figures_for_a_response_with_application_citations(tmp_path):
    """Figures remain associated with the answer after its citation block is persisted."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'chat_figures.db'}",
        log_dir=tmp_path / "logs",
        conversation_memory_limit=8,
    )
    repository = ConversationRepository(SQLiteDatabase(settings.database_url))
    service = ConversationService(repository, FakeStreamingRAGEngine(), FigureRepository(), settings)

    events = list(service.stream_chat(None, "Explain basalt."))
    assistant_message = events[-1].assistant_message

    assert assistant_message is not None
    assert assistant_message.figures == ["/tmp/igneous-page-5.png"]
    assert assistant_message.content.index("Basalt forms") < assistant_message.content.index("Sources")
