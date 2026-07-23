"""Conversation context preparation and deterministic follow-up interpretation."""

import re

from app.memory.models import ConversationMessage, MessageRole
from app.rag.llm import LLMClient

_FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|they|them|this|that|these|those|more|also|compare|difference|why|how|what about)\b",
    re.IGNORECASE,
)


class ConversationManager:
    """Build bounded history and context-aware retrieval queries from stored messages."""

    def __init__(self, memory_limit: int, llm_client: LLMClient | None = None) -> None:
        self._memory_limit = memory_limit
        self._llm_client = llm_client

    def recent_history(self, messages: list[ConversationMessage]) -> list[ConversationMessage]:
        """Keep the newest bounded turn window to prevent unbounded prompt growth."""
        return messages[-self._memory_limit :]

    def format_history(self, messages: list[ConversationMessage]) -> str:
        """Render prior turns as plainly labeled, markdown-safe prompt context."""
        return "\n".join(
            f"{message.role.value.title()}: {message.content}" for message in self.recent_history(messages)
        )

    def build_retrieval_query(self, question: str, messages: list[ConversationMessage]) -> str:
        """Expand likely follow-ups with recent user questions for context-aware retrieval."""
        normalized_question = question.strip()
        previous_messages = self.recent_history(messages)
        
        if not previous_messages or not self._looks_like_follow_up(normalized_question):
            return normalized_question
            
        if self._llm_client:
            history_str = "\n".join(
                f"{msg.role.value.title()}: {msg.content}" for msg in previous_messages
            )
            prompt = f"""Rewrite the following follow-up question to be a standalone question based on the conversation history. Do not answer the question, just rewrite it. If it is already standalone, return it as is.
            
Conversation History:
{history_str}

Follow-up Question: {normalized_question}

Standalone Question:"""
            try:
                rewritten = self._llm_client.generate(prompt).strip()
                if rewritten:
                    # Clean up quotes if the model wrapped it
                    return rewritten.strip('"\'')
            except Exception:
                pass
                
        # Fallback to the old logic if LLM is missing or fails
        previous_questions = [
            message.content for message in previous_messages if message.role is MessageRole.USER
        ]
        context_questions = previous_questions[-2:]
        return "\n".join(
            ["Previous study questions:", *context_questions, "Current follow-up:", normalized_question]
        )

    @staticmethod
    def _looks_like_follow_up(question: str) -> bool:
        """Detect compact reference-heavy questions without relying on an extra LLM call."""
        words = question.split()
        return len(words) <= 7 or bool(_FOLLOW_UP_PATTERN.search(question))
