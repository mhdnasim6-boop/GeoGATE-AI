"""Application service coordinating persistent memory with grounded streaming answers."""

from collections.abc import Iterator
from typing import Literal

from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.core.pipeline_logging import (
    begin_chat_turn,
    end_chat_turn,
    get_chat_pipeline_logger,
    log_pipeline_event,
)
from app.memory.manager import ConversationManager
from app.memory.models import Conversation, ConversationMessage, MessageRole, SourceCitation
from app.memory.repository import ConversationRepository
from app.prompts.grounded_answer import INSUFFICIENT_CONTEXT_RESPONSE
from app.rag.engine import GroundedRAGEngine, RAGResponse

logger = get_logger(__name__)


class ChatStreamEvent(BaseModel):
    """A UI-ready fragment or final persisted turn from the conversation service."""

    event_type: Literal["token", "complete"]
    token: str = ""
    response: RAGResponse | None = None
    assistant_message: ConversationMessage | None = None
    conversation_id: str


class ConversationService:
    """Persist user turns, resolve follow-ups, and persist validated assistant answers."""

    def __init__(
        self,
        repository: ConversationRepository,
        rag_engine: GroundedRAGEngine,
        ingestion_repository,
        settings: Settings | None = None,
    ) -> None:
        active_settings = settings or get_settings()
        self._repository = repository
        self._rag_engine = rag_engine
        self._ingestion_repository = ingestion_repository
        self._pipeline_logger = get_chat_pipeline_logger(active_settings)
        self._manager = ConversationManager(
            active_settings.conversation_memory_limit, 
            llm_client=getattr(rag_engine, "_llm_client", None)
        )

    def create_conversation(self, title: str = "New geology conversation") -> Conversation:
        """Start a new durable conversation independent of browser session state."""
        return self._repository.create_conversation(title)

    def get_messages(self, conversation_id: str) -> list[ConversationMessage]:
        """Load complete conversation history for display, newest first is intentionally avoided."""
        return self._repository.get_messages(conversation_id)

    def list_conversations(self) -> list[Conversation]:
        """Return recent durable conversations for navigation in the chat interface."""
        return self._repository.list_conversations()

    def stream_chat(self, conversation_id: str | None, question: str) -> Iterator[ChatStreamEvent]:
        """Stream and persist a single user-to-assistant turn with follow-up awareness."""
        turn_token = begin_chat_turn()
        try:
            yield from self._stream_chat(conversation_id, question)
        finally:
            end_chat_turn(turn_token)

    def _stream_chat(self, conversation_id: str | None, question: str) -> Iterator[ChatStreamEvent]:
        """Execute the existing turn workflow while emitting diagnostic-only events."""
        cleaned_question = question.strip()
        log_pipeline_event(
            self._pipeline_logger,
            "User submits question",
            question=question,
            cleaned_question=cleaned_question,
            conversation_id=conversation_id,
        )
        if not cleaned_question:
            log_pipeline_event(
                self._pipeline_logger,
                "ConversationService.ask()",
                invoked=False,
                reason="empty question",
            )
            raise ValueError("A study question is required.")
        conversation = self._resolve_conversation(conversation_id, cleaned_question)
        log_pipeline_event(
            self._pipeline_logger,
            "ConversationService.ask()",
            invoked=True,
            method="stream_chat",
            conversation_id=conversation.conversation_id,
        )
        
        self._repository.add_message(
            ConversationMessage(
                conversation_id=conversation.conversation_id,
                role=MessageRole.USER,
                content=cleaned_question,
            )
        )
        
        if self._is_greeting(cleaned_question):
            log_pipeline_event(
                self._pipeline_logger,
                "Question rewriting",
                applied=False,
                original_question=cleaned_question,
                retrieval_query=None,
                reason="greeting bypasses retrieval",
            )
            response_text = "Hello! I am GeoGATE AI. How can I help you with your GATE Geology studies today?"
            if "thank" in cleaned_question.lower():
                response_text = "You're welcome! Let me know if you have any more geology questions."
            elif "bye" in cleaned_question.lower():
                response_text = "Goodbye! Good luck with your studies."
                
            final_response = RAGResponse(answer=response_text, sufficient_context=True, confidence_score=1.0, sources=[])
            assistant_message = ConversationMessage(
                conversation_id=conversation.conversation_id,
                role=MessageRole.ASSISTANT,
                content=response_text,
                confidence_score=1.0,
                sources=[]
            )
            self._repository.add_message(assistant_message)
            log_pipeline_event(
                self._pipeline_logger,
                "Final UI response",
                conversation_id=conversation.conversation_id,
                sufficient_context=True,
                source_count=0,
                response=response_text,
                reason="greeting response",
            )
            yield ChatStreamEvent(
                event_type="token",
                token=response_text,
                conversation_id=conversation.conversation_id,
            )
            yield ChatStreamEvent(
                event_type="complete",
                response=final_response,
                assistant_message=assistant_message,
                conversation_id=conversation.conversation_id,
            )
            return

        previous_messages = self._repository.get_messages(conversation.conversation_id)
        # Exclude the just-added user message from history for retrieval logic
        previous_messages = previous_messages[:-1] 
        
        retrieval_query = self._manager.build_retrieval_query(cleaned_question, previous_messages)
        conversation_history = self._manager.format_history(previous_messages)
        log_pipeline_event(
            self._pipeline_logger,
            "Question rewriting",
            applied=retrieval_query != cleaned_question,
            original_question=cleaned_question,
            retrieval_query=retrieval_query,
            history_message_count=len(previous_messages),
            reason="follow-up query expanded" if retrieval_query != cleaned_question else "no rewrite needed",
        )

        override_chunks = None
        if self._is_simplification_request(cleaned_question) and previous_messages:
            last_message = previous_messages[-1]
            if last_message.role == MessageRole.ASSISTANT and last_message.sources:
                from app.retrieval.models import RetrievedChunk
                override_chunks = [
                    RetrievedChunk(
                        chunk_id=f"hist-{i}",
                        document_id="history",
                        content=source.content,
                        book_name=source.book_name,
                        page_number=source.page_number,
                        chapter=source.chapter,
                        section=source.section,
                        source_type="pdf",
                        semantic_score=source.confidence_score,
                    )
                    for i, source in enumerate(last_message.sources) if source.content
                ]
                # Fall back to None if no sources had content
                if not override_chunks:
                    override_chunks = None

        if override_chunks is not None:
            log_pipeline_event(
                self._pipeline_logger,
                "Retriever.search()",
                invoked=False,
                reason="using prior assistant-message source chunks",
                override_chunk_count=len(override_chunks),
            )

        final_response: RAGResponse | None = None
        try:
            for event in self._rag_engine.stream_answer(
                cleaned_question,
                retrieval_query=retrieval_query,
                conversation_history=conversation_history or None,
                override_chunks=override_chunks,
            ):
                if event.event_type == "token":
                    yield ChatStreamEvent(
                        event_type="token",
                        token=event.token,
                        conversation_id=conversation.conversation_id,
                    )
                elif event.response is not None:
                    final_response = event.response
        except Exception as error:
            logger.exception("Grounded response generation failed")
            log_pipeline_event(
                self._pipeline_logger,
                "RAG fallback",
                reason="exception escaped RAG generation",
                error_type=type(error).__name__,
                error=str(error),
            )
            final_response = RAGResponse(
                answer=INSUFFICIENT_CONTEXT_RESPONSE,
                sufficient_context=False,
                confidence_score=0.0,
                sources=[],
            )
            log_pipeline_event(
                self._pipeline_logger,
                "Fallback Decision",
                reason="Exception occurred",
                explanation=f"{type(error).__name__}: {error}",
                fallback_response=final_response.answer,
            )
            yield ChatStreamEvent(
                event_type="token",
                token=final_response.answer,
                conversation_id=conversation.conversation_id,
            )

        if final_response is None:
            log_pipeline_event(
                self._pipeline_logger,
                "RAG fallback",
                reason="RAG stream completed without a final response",
            )
            final_response = RAGResponse(
                answer=INSUFFICIENT_CONTEXT_RESPONSE,
                sufficient_context=False,
                confidence_score=0.0,
                sources=[],
            )
            log_pipeline_event(
                self._pipeline_logger,
                "Fallback Decision",
                reason="Other",
                explanation="RAG stream completed without a final response",
                fallback_response=final_response.answer,
            )
        
        from app.visuals.diagrams import resolve_diagrams_from_text
        diagrams = resolve_diagrams_from_text(final_response.answer)
        diagrams = list(set(diagrams))
        
        figures = []
        for source in final_response.sources:
            page_figures = self._ingestion_repository.get_figures(source.book_name, source.page_number)
            figures.extend(page_figures)
        figures = list(set(figures))

        assistant_message = ConversationMessage(
            conversation_id=conversation.conversation_id,
            role=MessageRole.ASSISTANT,
            content=final_response.answer,
            confidence_score=final_response.confidence_score,
            diagrams=diagrams,
            figures=figures,
            sources=[
                SourceCitation(
                    book_name=source.book_name,
                    page_number=source.page_number,
                    chapter=source.chapter,
                    section=source.section,
                    confidence_score=max(source.semantic_score, source.keyword_score),
                    content=source.content,
                )
                for source in final_response.sources
            ],
        )
        self._repository.add_message(assistant_message)
        log_pipeline_event(
            self._pipeline_logger,
            "Final UI response",
            conversation_id=conversation.conversation_id,
            sufficient_context=final_response.sufficient_context,
            source_count=len(final_response.sources),
            response_length=len(final_response.answer),
            response=final_response.answer,
            reason="grounded response persisted for Streamlit",
        )
        yield ChatStreamEvent(
            event_type="complete",
            response=final_response,
            assistant_message=assistant_message,
            conversation_id=conversation.conversation_id,
        )

    def _resolve_conversation(self, conversation_id: str | None, question: str) -> Conversation:
        """Use the active conversation when valid, otherwise create one from the first question."""
        if conversation_id:
            conversation = self._repository.get_conversation(conversation_id)
            if conversation is not None:
                return conversation
        title = question[:60].strip()
        return self._repository.create_conversation(title or "New geology conversation")

    @staticmethod
    def _is_greeting(text: str) -> bool:
        normalized = text.lower().strip().rstrip('!?.')
        greetings = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "thanks", "thank you", "bye", "goodbye"}
        return normalized in greetings

    @staticmethod
    def _is_simplification_request(text: str) -> bool:
        normalized = text.lower().strip()
        phrases = [
            "explain in simple words",
            "simple words",
            "give an example",
            "give me an example",
            "like i'm a beginner",
            "like i am a beginner",
            "summarize",
            "make it simpler",
            "explain simply",
            "explain it simply",
            "simplify",
            "too hard",
            "i don't understand",
        ]
        return any(phrase in normalized for phrase in phrases)
