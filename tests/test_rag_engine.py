"""Tests for strict context sufficiency gating before LLM generation."""

from app.prompts.grounded_answer import INSUFFICIENT_CONTEXT_RESPONSE
from app.rag.engine import GroundedRAGEngine
from app.retrieval.models import RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks, sufficient):
        self._chunks = chunks
        self._sufficient = sufficient

    def retrieve(self, question, top_k=None):
        del question, top_k
        return self._chunks

    def has_sufficient_context(self, chunks):
        assert chunks == self._chunks
        return self._sufficient


class RecordingLLM:
    def __init__(self, response="Grounded answer [igneous.pdf p. 4]."):
        self.response = response
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.response


def _source_chunk():
    return RetrievedChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        content="Granite cools slowly below Earth's surface.",
        book_name="igneous.pdf",
        page_number=4,
        chapter="Igneous Rocks",
        section="Granite",
        source_type="pdf",
        semantic_score=0.9,
    )


def test_engine_returns_mandatory_fallback_without_sufficient_context():
    """The LLM must never run when retrieval cannot support a grounded answer."""
    llm = RecordingLLM()
    response = GroundedRAGEngine(FakeRetriever([], False), llm).answer("What is granite?")

    assert response.answer == INSUFFICIENT_CONTEXT_RESPONSE
    assert response.sufficient_context is False
    assert response.sources == []
    assert llm.prompts == []


def test_engine_passes_provenance_rich_context_to_llm_when_sufficient():
    """The prompt must include exact retrieved context and source provenance."""
    chunk = _source_chunk()
    llm = RecordingLLM()
    response = GroundedRAGEngine(FakeRetriever([chunk], True), llm).answer("What is granite?")

    assert response.sufficient_context is True
    assert response.sources == [chunk]
    assert "Source: igneous.pdf" in llm.prompts[0]
    assert "Page: 4" in llm.prompts[0]
    assert "Chapter: Igneous Rocks" in llm.prompts[0]
    assert "Granite cools slowly" in llm.prompts[0]
    assert "Do not add sources, citations, references" in llm.prompts[0]
    assert "Sources\n\n1." in response.answer
    assert "Book:\nigneous.pdf" in response.answer


def test_engine_appends_citations_when_llm_returns_a_grounded_answer_without_them():
    """Citation formatting belongs to the application, not to the model."""
    llm = RecordingLLM(response="Granite is an intrusive rock.")
    response = GroundedRAGEngine(FakeRetriever([_source_chunk()], True), llm).answer("What is granite?")

    assert response.sufficient_context is True
    assert response.answer.startswith("Granite is an intrusive rock.")
    assert "Sources\n\n1." in response.answer
    assert "Book:\nigneous.pdf" in response.answer
    assert "Confidence:\nHigh" in response.answer


def test_engine_normalizes_a_model_citation_block_with_application_metadata():
    """A differently formatted model citation must never invalidate a grounded explanation."""
    llm = RecordingLLM(
        response="Granite is an intrusive rock.\n\nReferences:\nigneous.pdf, page 4, high confidence"
    )
    response = GroundedRAGEngine(FakeRetriever([_source_chunk()], True), llm).answer("What is granite?")

    assert response.sufficient_context is True
    assert "References:" not in response.answer
    assert response.answer.startswith("Granite is an intrusive rock.")
    assert "Sources\n\n1." in response.answer


def test_engine_falls_back_when_llm_generation_is_empty():
    """Fallback remains reserved for a genuine generation failure."""
    llm = RecordingLLM(response="")
    response = GroundedRAGEngine(FakeRetriever([_source_chunk()], True), llm).answer("What is granite?")

    assert response.answer == INSUFFICIENT_CONTEXT_RESPONSE
    assert response.sufficient_context is False
