"""Tests for semantic/keyword fusion, reranking, and evidence sufficiency."""

from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.rag.engine import GroundedRAGEngine
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import KeywordSearchResult
from app.vector_store.base import VectorSearchResult


class FakeEmbeddingModel:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FakeVectorStore:
    def upsert(self, chunks, vectors):
        del chunks, vectors

    def query(self, query_vector, limit):
        del query_vector, limit
        return [
            VectorSearchResult(
                chunk_id="chunk-a",
                content="Granite is an intrusive igneous rock.",
                distance=0.1,
                metadata={
                    "document_id": "doc-1",
                    "book_name": "igneous.pdf",
                    "page_number": 4,
                    "chapter": "Igneous Rocks",
                    "section": "Granite",
                    "source_type": "pdf",
                },
            ),
            VectorSearchResult(
                chunk_id="chunk-b",
                content="Basalt is an extrusive igneous rock.",
                distance=0.7,
                metadata={
                    "document_id": "doc-1",
                    "book_name": "igneous.pdf",
                    "page_number": 5,
                    "chapter": "Igneous Rocks",
                    "section": "Basalt",
                    "source_type": "pdf",
                },
            ),
        ]

    def delete_document(self, document_id):
        del document_id


class FakeKeywordSearcher:
    def search(self, query, limit):
        del query, limit
        return [
            KeywordSearchResult(
                chunk_id="chunk-b",
                document_id="doc-1",
                content="Basalt is an extrusive igneous rock.",
                book_name="igneous.pdf",
                page_number=5,
                chapter="Igneous Rocks",
                section="Basalt",
                source_type="pdf",
                keyword_score=0.95,
            )
        ]


class ReverseReranker:
    def score(self, query, chunks):
        del query
        return [0.1 if chunk.chunk_id == "chunk-a" else 0.9 for chunk in chunks]


class EmptyVectorStore(FakeVectorStore):
    """Simulate the observed no-semantic-hit path without changing retrieval code."""

    def query(self, query_vector, limit):
        del query_vector, limit
        return []


class BM25OnlyKeywordSearcher:
    """Reproduce a low raw BM25 hit that receives a high hybrid rerank score."""

    def search(self, query, limit):
        del query, limit
        return [
            KeywordSearchResult(
                chunk_id="bm25-only",
                document_id="doc-1",
                content="Geology studies the Earth, its materials, and its processes.",
                book_name="geology.pdf",
                page_number=7,
                chapter="Introduction",
                section="Definition",
                source_type="pdf",
                keyword_score=0.10956111849707,
            )
        ]


class IdentityReranker:
    def score(self, query, chunks):
        del query
        return [chunk.hybrid_score for chunk in chunks]


class RecordingLLM:
    def __init__(self):
        self.prompts: list[str] = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return "Geology studies Earth materials and processes [geology.pdf p. 7]."


def test_hybrid_retrieval_fuses_sources_reranks_and_keeps_required_metadata(tmp_path):
    """A strong lexical hit should be reranked above a weaker semantic-only candidate."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        log_dir=tmp_path / "logs",
        retrieval_top_k=2,
        retrieval_candidate_multiplier=2,
        retrieval_minimum_relevance_score=0.35,
    )
    retriever = HybridRetriever(
        embedding_model=FakeEmbeddingModel(),
        vector_store=FakeVectorStore(),
        keyword_searcher=FakeKeywordSearcher(),
        reranker=ReverseReranker(),
        settings=settings,
    )

    results = retriever.retrieve("How does basalt form?")

    assert [result.chunk_id for result in results] == ["chunk-b", "chunk-a"]
    assert results[0].book_name == "igneous.pdf"
    assert results[0].page_number == 5
    assert results[0].chapter == "Igneous Rocks"
    assert retriever.has_sufficient_context(results)

    retrieval_log = (tmp_path / "logs" / "retrieval.log").read_text(encoding="utf-8")
    assert "Retriever.search()" in retrieval_log
    assert "Vector search hit" in retrieval_log
    assert "BM25 search hit" in retrieval_log
    assert "Hybrid fusion" in retrieval_log
    assert "Threshold filtering" in retrieval_log
    assert "Final chunks" in retrieval_log


def test_bm25_only_hybrid_score_above_threshold_reaches_prompt_construction(tmp_path):
    """A reranked BM25-only hit passes the unchanged threshold using its hybrid score."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        log_dir=tmp_path / "logs",
        retrieval_top_k=5,
        retrieval_candidate_multiplier=3,
        retrieval_minimum_relevance_score=0.35,
    )
    retriever = HybridRetriever(
        embedding_model=FakeEmbeddingModel(),
        vector_store=EmptyVectorStore(),
        keyword_searcher=BM25OnlyKeywordSearcher(),
        reranker=IdentityReranker(),
        settings=settings,
    )
    llm = RecordingLLM()
    engine = GroundedRAGEngine(retriever, llm)

    response = engine.answer("What is geology?")

    assert response.sufficient_context is True
    assert [chunk.chunk_id for chunk in response.sources] == ["bm25-only"]
    assert response.sources[0].semantic_score == 0.0
    assert response.sources[0].keyword_score < settings.retrieval_minimum_relevance_score
    assert response.sources[0].hybrid_score > settings.retrieval_minimum_relevance_score
    assert len(llm.prompts) == 1
    assert "Geology studies the Earth" in llm.prompts[0]
    assert "Source: geology.pdf" in llm.prompts[0]

    retrieval_log = (tmp_path / "logs" / "retrieval.log").read_text(encoding="utf-8")
    chat_log = (tmp_path / "logs" / "chat_pipeline.log").read_text(encoding="utf-8")
    assert '"number_of_vector_hits": 0' in retrieval_log
    assert '"number_of_bm25_hits": 1' in retrieval_log
    assert '"accepted_chunk_ids": ["bm25-only"]' in retrieval_log
    assert '"comparison_score_field": "hybrid_score"' in retrieval_log
    assert f'"comparison_score": {response.sources[0].hybrid_score}' in retrieval_log
    assert '"accepted_chunk_ids": ["bm25-only"]' in chat_log
    assert '"invoked": true' in chat_log


def test_threshold_filtering_logs_the_hybrid_score_used_for_comparison(tmp_path):
    """Threshold diagnostics must identify the exact score field and value they compare."""
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        log_dir=tmp_path / "logs",
        retrieval_top_k=5,
        retrieval_candidate_multiplier=3,
        retrieval_minimum_relevance_score=0.35,
    )
    retriever = HybridRetriever(
        embedding_model=FakeEmbeddingModel(),
        vector_store=EmptyVectorStore(),
        keyword_searcher=BM25OnlyKeywordSearcher(),
        reranker=IdentityReranker(),
        settings=settings,
    )

    chunks = retriever.retrieve("What is geology?")
    expected_hybrid_score = chunks[0].hybrid_score

    assert retriever.has_sufficient_context(chunks)
    assert [chunk.chunk_id for chunk in chunks] == ["bm25-only"]

    retrieval_log = (tmp_path / "logs" / "retrieval.log").read_text(encoding="utf-8")
    assert '"comparison_score_field": "hybrid_score"' in retrieval_log
    assert f'"comparison_score": {expected_hybrid_score}' in retrieval_log
