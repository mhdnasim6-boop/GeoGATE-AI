"""Composition helpers for the Streamlit conversation interface."""

from collections.abc import Iterator

from app.core.config import Settings, get_settings
from app.database.sqlite import SQLiteDatabase
from app.memory.repository import ConversationRepository
from app.prompts.grounded_answer import INSUFFICIENT_CONTEXT_RESPONSE
from app.rag.factory import RAGComponents
from app.rag.llm import LLMClient
from app.services.chat_service import ConversationService
from app.services.tutor_service import TutorService


class SafeFallbackLLM:
    """Safe development client that never produces an answer without a configured provider."""

    def generate(self, prompt: str) -> str:
        """Return the project-wide insufficient-context response without using the prompt."""
        del prompt
        return INSUFFICIENT_CONTEXT_RESPONSE

    def stream(self, prompt: str) -> Iterator[str]:
        """Stream the safe response so UI streaming remains usable before provider setup."""
        yield self.generate(prompt)

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Return the safe response for a chat history."""
        del messages
        return INSUFFICIENT_CONTEXT_RESPONSE


def build_chat_service(
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    rag_components: RAGComponents | None = None,
) -> ConversationService:
    """Build a chat service around the configured local RAG stores and supplied LLM adapter.

    Production deployments should pass a real `LangChainLLMClient` or another `LLMClient`.
    Without one, the interface remains safely functional but always returns the mandatory
    no-answer response.
    """
    active_settings = settings or get_settings()
    database = SQLiteDatabase(active_settings.database_url)
    memory_repository = ConversationRepository(database)
    from app.document_loader.repository import IngestionRepository
    ingestion_repository = IngestionRepository(database)
    rag_components = rag_components or RAGComponents(active_settings)
    rag_engine = rag_components.build_engine(llm_client or SafeFallbackLLM())
    return ConversationService(memory_repository, rag_engine, ingestion_repository, active_settings)

def build_tutor_service(
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    rag_components: RAGComponents | None = None,
) -> TutorService:
    """Build the tutor service for quizzes and revision."""
    active_settings = settings or get_settings()
    database = SQLiteDatabase(active_settings.database_url)
    rag_components = rag_components or RAGComponents(active_settings)
    
    retriever = rag_components.retriever
    
    return TutorService(retriever, llm_client or SafeFallbackLLM(), database)
