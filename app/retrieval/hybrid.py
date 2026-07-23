"""Hybrid semantic-plus-keyword retrieval with deterministic evidence gating."""

from collections.abc import Sequence

from app.core.config import Settings, get_settings
from app.core.pipeline_logging import (
    get_retrieval_logger,
    log_pipeline_event,
    record_retrieval_diagnostics,
)
from app.embeddings.base import EmbeddingModel
from app.retrieval.keyword import SQLiteKeywordSearcher
from app.retrieval.models import RetrievedChunk
from app.retrieval.reranker import IdentityReranker, Reranker
from app.vector_store.base import VectorSearchResult, VectorStore


class HybridRetriever:
    """Fuse semantic and keyword evidence, then rerank a bounded candidate set."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        keyword_searcher: SQLiteKeywordSearcher,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._embedding_model = embedding_model
        self._vector_store = vector_store
        self._keyword_searcher = keyword_searcher
        self._reranker = reranker or IdentityReranker()
        self._settings = settings or get_settings()
        self._retrieval_logger = get_retrieval_logger(self._settings)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve top candidates through semantic search, FTS5, fusion, and reranking."""
        cleaned_query = query.strip()
        if not cleaned_query:
            record_retrieval_diagnostics(
                vector_hit_count=0,
                bm25_hit_count=0,
                hybrid_chunk_count=0,
                returned_chunk_count=0,
                retrieval_skipped=True,
            )
            log_pipeline_event(
                self._retrieval_logger,
                "Retriever.search()",
                original_query=query,
                result="skipped",
                reason="empty query",
            )
            return []
        result_limit = top_k or self._settings.retrieval_top_k
        candidate_limit = result_limit * self._settings.retrieval_candidate_multiplier
        log_pipeline_event(
            self._retrieval_logger,
            "Retriever.search()",
            original_query=query,
            embedding_query=cleaned_query,
            result_limit=result_limit,
            candidate_limit=candidate_limit,
        )
        log_pipeline_event(self._retrieval_logger, "Embedding query", query=cleaned_query)
        query_vector = self._embedding_model.embed_query(cleaned_query)
        semantic_matches = self._vector_store.query(query_vector, candidate_limit)
        record_retrieval_diagnostics(vector_hit_count=len(semantic_matches))
        log_pipeline_event(
            self._retrieval_logger,
            "Vector search",
            number_of_vector_hits=len(semantic_matches),
            candidate_limit=candidate_limit,
        )
        for rank, match in enumerate(semantic_matches, start=1):
            metadata = match.metadata
            log_pipeline_event(
                self._retrieval_logger,
                "Vector search hit",
                rank=rank,
                chunk_id=match.chunk_id,
                book=metadata.get("book_name", "Unknown"),
                page=metadata.get("page_number", "Unknown"),
                distance=match.distance,
                similarity_score=max(0.0, min(1.0, 1.0 - match.distance)),
                rejected=False,
                reason="passed to hybrid fusion",
            )
        keyword_matches = self._keyword_searcher.search(cleaned_query, candidate_limit)
        record_retrieval_diagnostics(bm25_hit_count=len(keyword_matches))
        log_pipeline_event(
            self._retrieval_logger,
            "BM25 search",
            number_of_bm25_hits=len(keyword_matches),
            candidate_limit=candidate_limit,
        )
        for rank, match in enumerate(keyword_matches, start=1):
            log_pipeline_event(
                self._retrieval_logger,
                "BM25 search hit",
                rank=rank,
                chunk_id=match.chunk_id,
                book=match.book_name,
                page=match.page_number,
                bm25_score=match.keyword_score,
                rejected=False,
                reason="passed to hybrid fusion",
            )
        candidates = self._fuse(semantic_matches, keyword_matches)
        log_pipeline_event(
            self._retrieval_logger,
            "Hybrid fusion",
            number_of_candidates=len(candidates),
            semantic_weight=self._settings.semantic_weight,
            keyword_weight=self._settings.keyword_weight,
        )
        for chunk in candidates:
            log_pipeline_event(
                self._retrieval_logger,
                "Hybrid fusion candidate",
                chunk_id=chunk.chunk_id,
                book=chunk.book_name,
                page=chunk.page_number,
                semantic_score=chunk.semantic_score,
                keyword_score=chunk.keyword_score,
                hybrid_score=chunk.hybrid_score,
            )
        candidates.sort(key=lambda item: item.hybrid_score, reverse=True)
        rerank_candidates = candidates[:candidate_limit]
        rerank_scores = self._reranker.score(cleaned_query, rerank_candidates)
        if len(rerank_scores) != len(rerank_candidates):
            raise ValueError("Reranker must return exactly one score per candidate.")
        normalized_scores = self._normalize(rerank_scores)
        reranked = [
            chunk.model_copy(
                update={
                    "rerank_score": raw_score,
                    "hybrid_score": 0.75 * normalized_score + 0.25 * chunk.hybrid_score,
                }
            )
            for chunk, raw_score, normalized_score in zip(
                rerank_candidates, rerank_scores, normalized_scores, strict=True)
        ]
        ranked_chunks = sorted(reranked, key=lambda item: item.hybrid_score, reverse=True)
        final_chunks = ranked_chunks[:result_limit]
        record_retrieval_diagnostics(
            hybrid_chunk_count=len(candidates),
            pre_threshold_chunk_count=len(final_chunks),
        )
        for rank, chunk in enumerate(ranked_chunks, start=1):
            rejected = rank > result_limit
            log_pipeline_event(
                self._retrieval_logger,
                "Hybrid fusion result",
                rank=rank,
                chunk_id=chunk.chunk_id,
                book=chunk.book_name,
                page=chunk.page_number,
                semantic_score=chunk.semantic_score,
                keyword_score=chunk.keyword_score,
                hybrid_score=chunk.hybrid_score,
                rerank_score=chunk.rerank_score,
                rejected=rejected,
                reason="outside configured top_k" if rejected else "returned for sufficiency check",
            )
        log_pipeline_event(
            self._retrieval_logger,
            "Chunks returned",
            count=len(final_chunks),
            chunk_ids=[chunk.chunk_id for chunk in final_chunks],
        )
        return final_chunks

    def has_sufficient_context(self, chunks: list[RetrievedChunk]) -> bool:
        """Keep only evidence-qualified chunks and report whether any remain.

        ``chunks`` is intentionally filtered in place.  This makes the exact
        threshold-accepted set the only context that the RAG engine can receive,
        instead of using thresholding solely as a separate boolean guard.
        """
        threshold = self._settings.retrieval_minimum_relevance_score
        candidate_count = len(chunks)
        sufficient = False
        accepted_chunks: list[RetrievedChunk] = []
        rejected_chunk_count = 0
        highest_comparison_score = 0.0
        for chunk in chunks:
            comparison_score = chunk.hybrid_score
            highest_comparison_score = max(highest_comparison_score, comparison_score)
            accepted = comparison_score >= threshold
            sufficient = sufficient or accepted
            if accepted:
                accepted_chunks.append(chunk)
            else:
                rejected_chunk_count += 1
            log_pipeline_event(
                self._retrieval_logger,
                "Threshold filtering",
                chunk_id=chunk.chunk_id,
                book=chunk.book_name,
                page=chunk.page_number,
                semantic_score=chunk.semantic_score,
                keyword_score=chunk.keyword_score,
                hybrid_score=chunk.hybrid_score,
                rerank_score=chunk.rerank_score,
                comparison_score_field="hybrid_score",
                comparison_score=comparison_score,
                threshold=threshold,
                rejected=not accepted,
                reason=(
                    "hybrid score below similarity threshold"
                    if not accepted
                    else "hybrid score met similarity threshold"
                ),
            )
        log_pipeline_event(
            self._retrieval_logger,
            "Threshold filtering result",
            candidate_chunk_count=candidate_count,
            sufficient_context=sufficient,
            threshold=threshold,
            comparison_score_field="hybrid_score",
            accepted_chunk_ids=[chunk.chunk_id for chunk in accepted_chunks],
            rejected_chunk_count=rejected_chunk_count,
        )
        log_pipeline_event(
            self._retrieval_logger,
            "Final chunks",
            count=len(accepted_chunks),
            chunks=[
                {
                    "chunk_id": chunk.chunk_id,
                    "book": chunk.book_name,
                    "page": chunk.page_number,
                    "semantic_score": chunk.semantic_score,
                    "keyword_score": chunk.keyword_score,
                    "hybrid_score": chunk.hybrid_score,
                    "comparison_score_field": "hybrid_score",
                    "comparison_score": chunk.hybrid_score,
                    "rejected": False,
                    "reason": "passed similarity threshold",
                }
                for chunk in accepted_chunks
            ],
            note="Evidence-qualified chunks are the exact list passed to RAG.",
        )
        chunks[:] = accepted_chunks
        record_retrieval_diagnostics(
            threshold=threshold,
            pre_threshold_chunk_count=candidate_count,
            threshold_accepted_chunk_count=len(accepted_chunks),
            threshold_rejected_chunk_count=rejected_chunk_count,
            comparison_score_field="hybrid_score",
            highest_comparison_score=highest_comparison_score,
            sufficient_context=sufficient,
        )
        log_pipeline_event(
            self._retrieval_logger,
            "Evidence sufficiency decision",
            sufficient_context=sufficient,
            accepted_chunk_count=len(chunks),
            accepted_chunk_ids=[chunk.chunk_id for chunk in chunks],
            rejected_chunk_count=rejected_chunk_count,
            reason=(
                "accepted chunks will be passed to RAG prompt construction"
                if sufficient
                else "no chunks passed the similarity threshold"
            ),
        )
        return sufficient

    def _fuse(
        self,
        semantic_matches: Sequence[VectorSearchResult],
        keyword_matches: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Merge equivalent chunk IDs and weight their semantic and lexical evidence."""
        candidates: dict[str, RetrievedChunk] = {}
        for s_match in semantic_matches:
            chunk = self._from_semantic_match(s_match)
            candidates[chunk.chunk_id] = chunk
        for k_match in keyword_matches:
            existing = candidates.get(k_match.chunk_id)
            if existing is None:
                candidates[k_match.chunk_id] = k_match
            else:
                candidates[k_match.chunk_id] = existing.model_copy(
                    update={"keyword_score": k_match.keyword_score}
                )
        weight_total = self._settings.semantic_weight + self._settings.keyword_weight
        if weight_total == 0:
            weight_total = 1.0
        return [
            chunk.model_copy(
                update={
                    "hybrid_score": (
                        self._settings.semantic_weight * chunk.semantic_score
                        + self._settings.keyword_weight * chunk.keyword_score
                    )
                    / weight_total
                }
            )
            for chunk in candidates.values()
        ]

    @staticmethod
    def _from_semantic_match(match: VectorSearchResult) -> RetrievedChunk:
        """Map Chroma's flat metadata into a validated provenance-rich result."""
        metadata = match.metadata
        return RetrievedChunk(
            chunk_id=match.chunk_id,
            document_id=str(metadata["document_id"]),
            content=match.content,
            book_name=str(metadata["book_name"]),
            page_number=int(metadata["page_number"]),
            chapter=str(metadata["chapter"]),
            section=str(metadata.get("section", "Unspecified")),
            source_type=str(metadata["source_type"]),
            semantic_score=max(0.0, min(1.0, 1.0 - match.distance)),
            metadata=dict(metadata),
        )

    @staticmethod
    def _normalize(scores: list[float]) -> list[float]:
        """Normalize arbitrary cross-encoder scores for stable fusion with hybrid scores."""
        if not scores:
            return []
        low, high = min(scores), max(scores)
        if low == high:
            return [1.0] * len(scores)
        return [(score - low) / (high - low) for score in scores]
