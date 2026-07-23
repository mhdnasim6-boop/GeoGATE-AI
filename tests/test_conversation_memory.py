"""Tests for persistent SQLite chat history and follow-up-aware context preparation."""

from app.database.sqlite import SQLiteDatabase
from app.memory.manager import ConversationManager
from app.memory.models import ConversationMessage, MessageRole, SourceCitation
from app.memory.repository import ConversationRepository


def test_conversation_repository_persists_messages_and_sources(tmp_path):
    """A fresh repository instance should read memory written by an earlier process."""
    database = SQLiteDatabase(f"sqlite:///{tmp_path / 'memory.db'}")
    repository = ConversationRepository(database)
    conversation = repository.create_conversation("Granite discussion")
    repository.add_message(
        ConversationMessage(
            conversation_id=conversation.conversation_id,
            role=MessageRole.USER,
            content="What is granite?",
        )
    )
    repository.add_message(
        ConversationMessage(
            conversation_id=conversation.conversation_id,
            role=MessageRole.ASSISTANT,
            content="Granite is intrusive [igneous.pdf p. 4].",
            confidence_score=0.84,
            sources=[
                SourceCitation(
                    book_name="igneous.pdf",
                    page_number=4,
                    chapter="Igneous Rocks",
                    confidence_score=0.84,
                )
            ],
        )
    )

    reloaded_messages = ConversationRepository(database).get_messages(conversation.conversation_id)

    assert [message.role for message in reloaded_messages] == [MessageRole.USER, MessageRole.ASSISTANT]
    assert reloaded_messages[1].sources[0].book_name == "igneous.pdf"
    assert reloaded_messages[1].confidence_score == 0.84


def test_conversation_manager_expands_reference_heavy_follow_up():
    """A short follow-up should include the preceding study question during retrieval."""
    messages = [
        ConversationMessage(
            conversation_id="conversation-1",
            role=MessageRole.USER,
            content="Explain the formation of granite.",
        ),
        ConversationMessage(
            conversation_id="conversation-1",
            role=MessageRole.ASSISTANT,
            content="Granite cools slowly [igneous.pdf p. 4].",
        ),
    ]

    retrieval_query = ConversationManager(memory_limit=6).build_retrieval_query("What about basalt?", messages)

    assert "Explain the formation of granite." in retrieval_query
    assert retrieval_query.endswith("What about basalt?")


def test_conversation_manager_rewrites_query_with_llm():
    """If an LLM is provided, it should rewrite the follow-up instead of concatenating."""
    class FakeLLM:
        def generate(self, prompt: str) -> str:
            return '"Can you explain basalt formation?"'

    messages = [
        ConversationMessage(
            conversation_id="conversation-1",
            role=MessageRole.USER,
            content="Explain the formation of granite.",
        ),
    ]

    retrieval_query = ConversationManager(memory_limit=6, llm_client=FakeLLM()).build_retrieval_query("What about basalt?", messages)

    assert retrieval_query == "Can you explain basalt formation?"
