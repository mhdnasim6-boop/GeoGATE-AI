"""Factory for creating LLM clients based on configuration."""

from app.core.config import Settings
from app.rag.llm import LLMClient
from app.rag.providers.ollama import OllamaLLMClient

def build_llm_client(settings: Settings) -> LLMClient:
    """Build the LLM client configured in the environment."""
    provider = settings.llm_provider.lower()
    
    if provider == "ollama":
        return OllamaLLMClient(
            base_url=settings.ollama_url,
            model=settings.ollama_model,
            timeout=float(settings.ollama_timeout),
        )
    
    # Placeholder for other providers requested in future (openai, gemini, anthropic)
    # They would be implemented similarly and selected here.
    raise NotImplementedError(f"LLM provider '{provider}' is not yet fully implemented.")
