"""Grounded answer orchestration with a hard retrieval-sufficiency guardrail."""

from collections.abc import Iterator
from math import ceil
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.pipeline_logging import (
    get_chat_pipeline_logger,
    get_retrieval_diagnostics,
    log_pipeline_event,
)
from app.prompts.grounded_answer import INSUFFICIENT_CONTEXT_RESPONSE, build_grounded_prompt
from app.rag.citations import CitationStreamFilter, postprocess_grounded_response
from app.rag.llm import LLMClient
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import RetrievedChunk


class RAGResponse(BaseModel):
    """An answer and the exact source chunks considered safe enough to use."""

    answer: str
    sufficient_context: bool
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    sources: list[RetrievedChunk] = Field(default_factory=list)


class RAGStreamEvent(BaseModel):
    """A token or final result produced by a grounded streaming generation operation."""

    event_type: Literal["token", "complete"]
    token: str = ""
    response: RAGResponse | None = None


class GroundedRAGEngine:
    """Call an LLM only after hybrid retrieval supplies sufficient study-material evidence."""

    def __init__(self, retriever: HybridRetriever, llm_client: LLMClient) -> None:
        self._retriever = retriever
        self._llm_client = llm_client
        settings = getattr(retriever, "_settings", None) or get_settings()
        self._pipeline_logger = get_chat_pipeline_logger(settings)

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        retrieval_query: str | None = None,
        conversation_history: str | None = None,
        override_chunks: list[RetrievedChunk] | None = None,
    ) -> RAGResponse:
        """Retrieve source-bound context or return the mandatory no-answer response."""
        log_pipeline_event(
            self._pipeline_logger,
            "RAGEngine.generate()",
            mode="synchronous",
            question=question,
            retrieval_query=retrieval_query or question,
            uses_override_chunks=override_chunks is not None,
        )
        chunks = override_chunks if override_chunks is not None else self._retrieve(question, retrieval_query, top_k)
        sufficient_context = self._retriever.has_sufficient_context(chunks)
        self._log_chunks_returned(chunks)
        self._log_evidence_sufficiency_decision(sufficient_context, chunks)
        if not sufficient_context:
            self._log_skipped_llm_prompt(chunks, "retrieval did not satisfy the evidence threshold")
            self._log_skipped_llm_response("retrieval did not satisfy the evidence threshold")
            log_pipeline_event(
                self._pipeline_logger,
                "LLM invocation",
                invoked=False,
                reason="retrieval did not satisfy the evidence threshold",
            )
            fallback = self._fallback_response()
            log_pipeline_event(
                self._pipeline_logger,
                "RAG final response",
                sufficient_context=False,
                reason="insufficient retrieved context",
                response=fallback.answer,
            )
            self._log_fallback_decision(self._context_fallback_reason(chunks), fallback)
            return fallback
        confidence = self._confidence(chunks)
        prompt = build_grounded_prompt(question, chunks, confidence, conversation_history)
        self._log_llm_prompt(prompt, chunks)
        log_pipeline_event(self._pipeline_logger, "LLM invocation", invoked=True, mode="generate")
        response = self._llm_client.generate(prompt).strip()
        self._log_llm_raw_response(response)
        return self._validated_response(response, chunks)

    def stream_answer(
        self,
        question: str,
        top_k: int | None = None,
        retrieval_query: str | None = None,
        conversation_history: str | None = None,
        override_chunks: list[RetrievedChunk] | None = None,
    ) -> Iterator[RAGStreamEvent]:
        """Stream a grounded answer and emit a validated final response event."""
        log_pipeline_event(
            self._pipeline_logger,
            "RAGEngine.generate()",
            mode="streaming",
            question=question,
            retrieval_query=retrieval_query or question,
            uses_override_chunks=override_chunks is not None,
        )
        chunks = override_chunks if override_chunks is not None else self._retrieve(question, retrieval_query, top_k)
        sufficient_context = self._retriever.has_sufficient_context(chunks)
        self._log_chunks_returned(chunks)
        self._log_evidence_sufficiency_decision(sufficient_context, chunks)
        if not sufficient_context:
            self._log_skipped_llm_prompt(chunks, "retrieval did not satisfy the evidence threshold")
            self._log_skipped_llm_response("retrieval did not satisfy the evidence threshold")
            fallback = self._fallback_response()
            log_pipeline_event(
                self._pipeline_logger,
                "LLM invocation",
                invoked=False,
                reason="retrieval did not satisfy the evidence threshold",
            )
            log_pipeline_event(
                self._pipeline_logger,
                "RAG final response",
                sufficient_context=False,
                reason="insufficient retrieved context",
                response=fallback.answer,
            )
            self._log_fallback_decision(self._context_fallback_reason(chunks), fallback)
            yield RAGStreamEvent(event_type="token", token=fallback.answer)
            yield RAGStreamEvent(event_type="complete", response=fallback)
            return

        confidence = self._confidence(chunks)
        prompt = build_grounded_prompt(question, chunks, confidence, conversation_history)
        self._log_llm_prompt(prompt, chunks)
        response_parts: list[str] = []
        stream_filter = CitationStreamFilter()
        stream_method = getattr(self._llm_client, "stream", None)
        if callable(stream_method):
            log_pipeline_event(self._pipeline_logger, "LLM invocation", invoked=True, mode="stream")
            for token in stream_method(prompt):
                response_parts.append(token)
                explanation_token = stream_filter.feed(token)
                if explanation_token:
                    yield RAGStreamEvent(event_type="token", token=explanation_token)
        else:
            log_pipeline_event(self._pipeline_logger, "LLM invocation", invoked=True, mode="generate")
            response = self._llm_client.generate(prompt)
            response_parts.append(response)
            explanation_token = stream_filter.feed(response)
            if explanation_token:
                yield RAGStreamEvent(event_type="token", token=explanation_token)
        remaining_explanation = stream_filter.finish()
        if remaining_explanation:
            yield RAGStreamEvent(event_type="token", token=remaining_explanation)
        response_text = "".join(response_parts).strip()
        self._log_llm_raw_response(response_text)
        final_response = self._validated_response(response_text, chunks)
        yield RAGStreamEvent(event_type="complete", response=final_response)

    def _retrieve(
        self, question: str, retrieval_query: str | None, top_k: int | None
    ) -> list[RetrievedChunk]:
        """Retrieve against a context-enriched query while preserving the user's wording for generation."""
        return self._retriever.retrieve(retrieval_query or question, top_k=top_k)

    def _validated_response(self, response: str, chunks: list[RetrievedChunk]) -> RAGResponse:
        """Validate generation and application-owned citations without parsing model formatting."""
        if not chunks:
            return self._log_invalid_response("No retrieved chunks available for citation attachment")
        if not response:
            return self._log_invalid_response("LLM returned an empty response")
        if response == INSUFFICIENT_CONTEXT_RESPONSE:
            return self._log_invalid_response("LLM returned the mandatory insufficient-context response")
        postprocessed = postprocess_grounded_response(response, chunks)
        log_pipeline_event(
            self._pipeline_logger,
            "Application-generated citation block",
            citation_block=postprocessed.citation_block,
            citation_block_length=len(postprocessed.citation_block),
            citation_count=len(chunks),
        )
        if not postprocessed.explanation:
            return self._log_invalid_response("LLM response contained no explanation after citation normalization")
        if not postprocessed.citation_block:
            return self._log_invalid_response("Application could not attach retrieved-source citations")
        final_response = RAGResponse(
            answer=postprocessed.answer,
            sufficient_context=True,
            confidence_score=self._confidence(chunks),
            sources=chunks,
        )
        log_pipeline_event(
            self._pipeline_logger,
            "Response validation",
            valid=True,
            generated_response_non_empty=True,
            retrieved_chunk_count=len(chunks),
            citations_attached=True,
            reason="application-generated citations validated",
        )
        log_pipeline_event(
            self._pipeline_logger,
            "RAG final response",
            sufficient_context=True,
            reason="validated explanation with application-generated citations",
            response_length=len(final_response.answer),
        )
        log_pipeline_event(
            self._pipeline_logger,
            "Final response returned",
            response=final_response.answer,
            response_length=len(final_response.answer),
            source_count=len(chunks),
        )
        return final_response

    def _log_llm_raw_response(self, response: str) -> None:
        """Keep model output distinct from application-owned answer post-processing."""
        log_pipeline_event(
            self._pipeline_logger,
            "LLM raw response",
            response_length=len(response),
            response=response,
        )

    def _log_chunks_returned(self, chunks: list[RetrievedChunk]) -> None:
        """Record the exact threshold-accepted evidence passed to RAG."""
        log_pipeline_event(
            self._pipeline_logger,
            "Chunks returned to RAG",
            count=len(chunks),
            threshold_accepted=True,
            chunks=[
                {
                    "chunk_id": chunk.chunk_id,
                    "book": chunk.book_name,
                    "page": chunk.page_number,
                    "semantic_score": chunk.semantic_score,
                    "keyword_score": chunk.keyword_score,
                    "hybrid_score": chunk.hybrid_score,
                }
                for chunk in chunks
            ],
        )

    def _log_evidence_sufficiency_decision(
        self, sufficient_context: bool, chunks: list[RetrievedChunk]
    ) -> None:
        """Show that the prompt guard is based on the same list it will receive."""
        log_pipeline_event(
            self._pipeline_logger,
            "Evidence sufficiency decision",
            sufficient_context=sufficient_context,
            accepted_chunk_count=len(chunks),
            accepted_chunk_ids=[chunk.chunk_id for chunk in chunks],
            reason=(
                "accepted chunks will be passed to prompt construction"
                if sufficient_context
                else "no accepted chunks available for prompt construction"
            ),
        )

    def _log_llm_prompt(self, prompt: str, chunks: list[RetrievedChunk]) -> None:
        """Record the final prompt exactly as it is passed to the configured LLM."""
        log_pipeline_event(
            self._pipeline_logger,
            "LLM prompt",
            prompt_length=len(prompt),
            token_estimate=ceil(len(prompt) / 4),
            number_of_chunks=len(chunks),
            prompt=prompt,
        )

    def _log_skipped_llm_prompt(self, chunks: list[RetrievedChunk], reason: str) -> None:
        """Make an intentionally skipped generation distinguishable from an empty prompt."""
        log_pipeline_event(
            self._pipeline_logger,
            "LLM prompt",
            prompt_length=0,
            token_estimate=0,
            number_of_chunks=len(chunks),
            created=False,
            reason=reason,
        )

    def _log_skipped_llm_response(self, reason: str) -> None:
        """Record that the response is absent because invocation was intentionally skipped."""
        log_pipeline_event(
            self._pipeline_logger,
            "LLM response",
            response_length=0,
            response=None,
            generated=False,
            reason=reason,
        )

    def _log_invalid_response(self, reason: str) -> RAGResponse:
        """Log a guardrail rejection while preserving the existing fallback behavior."""
        fallback = self._fallback_response()
        log_pipeline_event(
            self._pipeline_logger,
            "Response validation",
            valid=False,
            reason=reason,
        )
        log_pipeline_event(
            self._pipeline_logger,
            "RAG final response",
            sufficient_context=False,
            reason=reason,
            response=fallback.answer,
        )
        self._log_fallback_decision("Other", fallback, explanation=reason)
        return fallback

    def _context_fallback_reason(self, chunks: list[RetrievedChunk]) -> str:
        """Classify a rejected retrieval using observed pipeline diagnostics only."""
        diagnostics = get_retrieval_diagnostics()
        vector_hits = diagnostics.get("vector_hit_count")
        bm25_hits = diagnostics.get("bm25_hit_count")
        pre_threshold_count = diagnostics.get("pre_threshold_chunk_count", 0)
        rejected_count = diagnostics.get("threshold_rejected_chunk_count", 0)

        if pre_threshold_count and rejected_count == pre_threshold_count:
            return "All chunks filtered by similarity threshold"

        if not chunks:
            if vector_hits == 0 and bm25_hits == 0:
                return "No vector search results and no BM25 results"
            if diagnostics.get("hybrid_chunk_count") == 0:
                return "Hybrid search returned zero chunks"
            if vector_hits == 0:
                return "No vector search results"
            if bm25_hits == 0:
                return "No BM25 results"
            return "Empty context passed to RAG engine"

        threshold = diagnostics.get("threshold")
        highest_score = diagnostics.get("highest_comparison_score")
        if threshold is not None and highest_score is not None and highest_score < threshold:
            return "Confidence below threshold"

        return "Other"

    def _log_fallback_decision(
        self, reason: str, fallback: RAGResponse, *, explanation: str | None = None
    ) -> None:
        """Emit the last event before exposing the mandatory insufficient-context response."""
        diagnostics = get_retrieval_diagnostics()
        details: dict[str, Any] = {
            "reason": reason,
            "fallback_response": fallback.answer,
            "pre_threshold_chunk_count": diagnostics.get("pre_threshold_chunk_count"),
            "accepted_chunk_count": diagnostics.get("threshold_accepted_chunk_count"),
            "vector_hit_count": diagnostics.get("vector_hit_count"),
            "bm25_hit_count": diagnostics.get("bm25_hit_count"),
            "hybrid_chunk_count": diagnostics.get("hybrid_chunk_count"),
            "threshold": diagnostics.get("threshold"),
            "comparison_score_field": diagnostics.get("comparison_score_field"),
            "highest_comparison_score": diagnostics.get("highest_comparison_score"),
        }
        if explanation is not None:
            details["explanation"] = explanation
        log_pipeline_event(self._pipeline_logger, "Fallback Decision", **details)

    @staticmethod
    def _fallback_response() -> RAGResponse:
        """Build the mandatory safe response for absent or invalid evidence."""
        return RAGResponse(
            answer=INSUFFICIENT_CONTEXT_RESPONSE,
            sufficient_context=False,
            confidence_score=0.0,
            sources=[],
        )

    @staticmethod
    def _confidence(chunks: list[RetrievedChunk]) -> float:
        """Use the strongest available retrieval score, never a model-supplied estimate."""
        return max(
            (
                chunk.hybrid_score
                if chunk.hybrid_score > 0
                else max(chunk.semantic_score, chunk.keyword_score)
                for chunk in chunks
            ),
            default=0.0,
        )
