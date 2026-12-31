"""Quick API tests that need no LLM: pytest"""
import pytest
from fastapi.testclient import TestClient

import api


class FakeIndex:
    chunks = {"id": {"text": "Granite is pale.", "book": "a.pdf", "page": 9}}

    def update(self, pdfs):
        pass

    def search(self, question):
        return list(self.chunks.values())


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "StudyIndex", FakeIndex)
    with TestClient(api.app) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "chunks": 1}


def test_ask_returns_the_answer_and_its_page(client, monkeypatch):
    monkeypatch.setattr("rag.call_llm", lambda prompt: "Granite is pale [1].")
    reply = client.post("/ask", json={"question": "What colour is granite?"})
    assert reply.status_code == 200
    assert reply.json() == {"answer": "Granite is pale [1].", "sources": [
        {"number": 1, "book": "a.pdf", "page": 9, "text": "Granite is pale."}]}


def test_empty_question_is_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_llm_failure_gives_a_clear_error(client, monkeypatch):
    def fail(prompt):
        raise ConnectionError
    monkeypatch.setattr("rag.call_llm", fail)
    reply = client.post("/ask", json={"question": "What colour is granite?"})
    assert reply.status_code == 503
    assert "Ollama" in reply.json()["detail"]
