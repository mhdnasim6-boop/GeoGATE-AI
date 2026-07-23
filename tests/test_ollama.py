"""Tests for the Ollama LLM provider."""

import httpx
import pytest
from unittest.mock import Mock, patch

from app.rag.providers.ollama import OllamaLLMClient

def test_ollama_generate_success():
    """It should extract the text response on success."""
    client = OllamaLLMClient("http://localhost", "llama")
    
    mock_response = Mock()
    mock_response.raise_for_status = Mock()
    mock_response.json.return_value = {"response": "Rock solid."}
    
    with patch.object(client.client, "post", return_value=mock_response):
        result = client.generate("Hello")
        
    assert result == "Rock solid."

def test_ollama_generate_fallback():
    """It should return a fallback string when the provider is offline."""
    client = OllamaLLMClient("http://localhost", "llama")
    
    with patch.object(client.client, "post", side_effect=httpx.RequestError("Offline")):
        result = client.generate("Hello")
        
    assert "offline" in result.lower()
