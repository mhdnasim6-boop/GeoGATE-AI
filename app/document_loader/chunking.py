"""Intelligent text chunking utilizing Langchain text splitters."""

from dataclasses import dataclass
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.document_loader.models import DocumentChunk, LoadedDocument

@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Size limits for deterministic character-based chunks."""

    chunk_size: int = 800
    chunk_overlap: int = 150

    def __post_init__(self) -> None:
        if self.chunk_size < 200:
            raise ValueError("chunk_size must be at least 200 characters.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")


class TextChunker:
    """Use LangChain splitters to intelligently chunk documents."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self._config = config or ChunkingConfig()
        
        # Headers to preserve for markdown documents
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on, strip_headers=False
        )
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.chunk_overlap,
        )

    def chunk_document(self, document: LoadedDocument) -> list[DocumentChunk]:
        """Return non-empty chunks with all required source metadata attached."""
        chunks: list[DocumentChunk] = []
        for page in document.pages:
            text = page.text.strip()
            if not text:
                continue
                
            # Step 1: Split by markdown headers if they exist
            md_docs = self.markdown_splitter.split_text(text)
            
            # Step 2: Fallback to recursive character splitting if sections are still too big
            split_docs = self.recursive_splitter.split_documents(md_docs)
            
            for doc in split_docs:
                content = doc.page_content.strip()
                if not content:
                    continue
                    
                # Inherit chapter and section from Markdown header if detected
                chapter = page.chapter
                section = page.section
                
                if "Header 1" in doc.metadata:
                    chapter = doc.metadata["Header 1"]
                if "Header 2" in doc.metadata:
                    section = doc.metadata["Header 2"]
                    
                chunks.append(
                    DocumentChunk(
                        document_id=document.metadata.document_id,
                        document_name=document.metadata.document_name,
                        page_number=page.page_number,
                        chapter=chapter,
                        section=section,
                        source_type=document.metadata.source_type,
                        chunk_index=len(chunks),
                        content=content,
                        metadata=dict(page.metadata),
                    )
                )
        return chunks
