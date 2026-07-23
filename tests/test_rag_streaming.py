"""Tests for streaming grounded generation and post-stream citation validation."""

from app.rag.engine import GroundedRAGEngine
from app.retrieval.models import RetrievedChunk


class SufficientRetriever:
    def retrieve(self, query, top_k=None):
        del query, top_k
        return [
            RetrievedChunk(
                chunk_id="chunk-1",
                document_id="doc-1",
                content="Granite cools slowly below the surface.",
                book_name="igneous.pdf",
                page_number=4,
                chapter="Igneous Rocks",
                source_type="pdf",
                semantic_score=0.9,
            )
        ]

    def has_sufficient_context(self, chunks):
        return bool(chunks)


class StreamingLLM:
    def generate(self, prompt):
        return "Granite cools slowly."

    def stream(self, prompt):
        del prompt
        yield "Granite cools slowly "
        yield "below the surface.\n\nSources:\nigneous.pdf, page 4"


def test_streaming_engine_emits_tokens_then_a_confidence_scored_final_response():
    """The final event must contain validated sources after token-by-token delivery."""
    events = list(
        GroundedRAGEngine(SufficientRetriever(), StreamingLLM()).stream_answer(
            "What is granite?", conversation_history="User: Explain granite"
        )
    )

    assert all(event.event_type == "token" for event in events[:-1])
    assert events[-1].event_type == "complete"
    assert events[-1].response is not None
    assert events[-1].response.sufficient_context is True
    assert events[-1].response.confidence_score == 0.9
    assert "Sources" not in "".join(event.token for event in events if event.event_type == "token")
    assert events[-1].response.answer.startswith("Granite cools slowly below the surface.")
    assert "Sources\n\n1." in events[-1].response.answer
