"""Ollama LLM Provider Implementation."""

import json
from collections.abc import Iterator
import httpx

from app.rag.llm import LLMClient
from app.core.logging import get_logger

logger = get_logger(__name__)

class OllamaLLMClient:
    """A graceful native HTTP client for Ollama LLMs."""

    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.client = httpx.Client(timeout=timeout)

    def generate(self, prompt: str) -> str:
        """Generate a complete text response via Ollama's /api/generate endpoint."""
        try:
            response = self.client.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
            )
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except httpx.RequestError as e:
            logger.error("Failed to connect to Ollama.", exc_info=e)
            return "I am currently offline or unable to reach my reasoning engine (Ollama)."
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama returned HTTP error: {e.response.status_code}", exc_info=e)
            return "I encountered an error while processing the request."

    def stream(self, prompt: str) -> Iterator[str]:
        """Yield streaming chunks from Ollama's /api/generate endpoint."""
        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": True},
                timeout=self.timeout,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        yield data.get("response", "")
                    except json.JSONDecodeError:
                        continue
        except httpx.RequestError as e:
            logger.error("Failed to stream from Ollama.", exc_info=e)
            yield "I am currently offline or unable to reach my reasoning engine (Ollama)."
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama stream returned HTTP error: {e.response.status_code}", exc_info=e)
            yield "I encountered an error while processing the request."
            
    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send a conversational array to Ollama's /api/chat endpoint."""
        try:
            response = self.client.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model, "messages": messages, "stream": False},
            )
            response.raise_for_status()
            message = response.json().get("message", {})
            return message.get("content", "").strip()
        except httpx.RequestError as e:
            logger.error("Failed to connect to Ollama chat.", exc_info=e)
            return "I am currently offline or unable to reach my reasoning engine (Ollama)."
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama chat returned HTTP error: {e.response.status_code}", exc_info=e)
            return "I encountered an error while processing the request."

    def check_health(self) -> None:
        """Perform diagnostics and verify the configured model exists in Ollama."""
        # 1. Check /api/tags
        try:
            # Use a short timeout of 5 seconds for connectivity checks to avoid hanging
            response = httpx.get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
            data = response.json()
        except httpx.RequestError as e:
            raise RuntimeError(f"Could not connect to Ollama at {self.base_url}. Is Ollama running?") from e
        except Exception as e:
            raise RuntimeError(f"Failed diagnostics on Ollama /api/tags: {e}") from e

        # 2. Verify model exists
        models = [m.get("name") for m in data.get("models", [])]
        # Normalize and find match
        model_found = False
        target = self.model
        if target in models:
            model_found = True
        else:
            normalized_target = target.split(":")[0]
            for m in models:
                if m == target or (m and m.split(":")[0] == normalized_target):
                    model_found = True
                    break
        
        if not model_found:
            raise RuntimeError(
                f"The configured Ollama model '{self.model}' is not installed.\n"
                f"Run:\n\n"
                f"ollama pull {self.model}"
            )
            
        # 3. Verify /api/generate works with a lightweight prompt
        try:
            resp = httpx.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": "healthcheck", "stream": False, "options": {"num_predict": 1}},
                timeout=10.0
            )
            resp.raise_for_status()
        except Exception as e:
            raise RuntimeError(f"Ollama generation health check failed for model '{self.model}': {e}") from e
