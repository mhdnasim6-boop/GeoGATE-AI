"""Strict grounded-answer prompt construction from retrieved study material."""

from app.retrieval.models import RetrievedChunk

INSUFFICIENT_CONTEXT_RESPONSE = "I couldn't find sufficient information in the uploaded study materials."


def build_grounded_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    confidence_score: float,
    conversation_history: str | None = None,
) -> str:
    """Build a closed-book prompt whose only permitted evidence is retrieved context."""
    context = "\n\n".join(
        (
            f"[Source: {chunk.book_name} | Page: {chunk.page_number} | "
            f"Chapter: {chunk.chapter} | Confidence: High]\n{chunk.content}"
        )
        for chunk in chunks
    )
    history_section = (
        f"\nConversation history (use only to resolve references in the current question):\n{conversation_history}\n"
        if conversation_history
        else ""
    )
    del confidence_score
    return f"""You are GeoGATE AI, a study-material assistant for GATE Geology.
Answer ONLY from the supplied study-material excerpts. Never hallucinate. Never use outside knowledge.

Write only the explanatory answer. Do not add sources, citations, references, page numbers, or confidence labels. The application appends verified source metadata after generation.

Question:
{question}
{history_section}

Study-material excerpts:
{context}
"""
