"""Composition root for the default local embedding, retrieval, and RAG stack."""

from app.core.config import Settings, get_settings
from app.database.sqlite import SQLiteDatabase
from app.document_loader.repository import IngestionRepository
from app.embeddings.pipeline import EmbeddingPipeline
from app.embeddings.sentence_transformer import SentenceTransformerEmbeddingModel
from app.rag.engine import GroundedRAGEngine
from app.rag.llm import LLMClient
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import SQLiteKeywordSearcher
from app.retrieval.reranker import SentenceTransformersReranker
from app.vector_store.chroma_store import ChromaVectorStore


class RAGComponents:
    """Convenient bundle of RAG services sharing one configured persistence boundary."""

    def __init__(self, settings: Settings | None = None) -> None:
        active_settings = settings or get_settings()
        database = SQLiteDatabase(active_settings.database_url)
        database.initialize()
        repository = IngestionRepository(database)
        embedding_model = SentenceTransformerEmbeddingModel(active_settings.embedding_model_name)
        vector_store = ChromaVectorStore(
            active_settings.chroma_persist_directory,
            active_settings.chroma_collection_name,
        )
        self.embedding_pipeline = EmbeddingPipeline(repository, embedding_model, vector_store)
        self.retriever = HybridRetriever(
            embedding_model=embedding_model,
            vector_store=vector_store,
            keyword_searcher=SQLiteKeywordSearcher(database),
            reranker=SentenceTransformersReranker(active_settings.reranker_model_name),
            settings=active_settings,
        )

    def build_engine(self, llm_client: LLMClient) -> GroundedRAGEngine:
        """Create a grounded answer engine with an explicitly supplied LLM adapter."""
        return GroundedRAGEngine(retriever=self.retriever, llm_client=llm_client)
