"""Minimal port for passing retrieved context to any LangChain-compatible LLM."""

from collections.abc import Iterator
from typing import Any, Protocol


class LLMClient(Protocol):
    """Generate a text response from an already-grounded prompt."""

    def generate(self, prompt: str) -> str:
        """Return a response string for the supplied prompt."""

    def stream(self, prompt: str) -> Iterator[str]:
        """Yield response fragments for the supplied prompt."""
        
    def chat(self, messages: list[dict[str, str]]) -> str:
        """Return a response given a history of conversational messages."""


class LangChainLLMClient:
    """Adapter for a LangChain runnable or chat model supplied by the application layer."""

    def __init__(self, runnable: Any) -> None:
        self._runnable = runnable

    def generate(self, prompt: str) -> str:
        """Invoke a LangChain-compatible object and consistently unwrap its content."""
        response = self._runnable.invoke(prompt)
        return self._to_text(response).strip()

    def stream(self, prompt: str) -> Iterator[str]:
        """Yield text fragments from LangChain's standard streaming interface."""
        for response in self._runnable.stream(prompt):
            text = self._to_text(response)
            if text:
                yield text

    @staticmethod
    def _to_text(response: Any) -> str:
        """Extract message content from common LangChain return and chunk types."""
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                item if isinstance(item, str) else str(item.get("text", ""))
                for item in content
            )
        return str(content)
