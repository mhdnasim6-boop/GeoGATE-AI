# Architecture

GeoGATE AI is built as a robust, modular Retrieval-Augmented Generation (RAG) platform.

## System Diagram

```mermaid
graph TD
    UI[Streamlit Frontend] -->|API Requests| API[FastAPI Backend]
    API --> ServiceLayer[Service Layer]
    
    subgraph Service Layer
        Chat[Chat Service]
        Tutor[Tutor Service]
        Ingestion[Ingestion Service]
    end
    
    ServiceLayer --> RAG[RAG Engine]
    
    subgraph Data Stores
        SQLite[(SQLite)]
        Chroma[(ChromaDB)]
    end
    
    RAG -->|Hybrid Retrieval| SQLite
    RAG -->|Vector Search| Chroma
    
    RAG -->|Generation| LLM((Large Language Model))
```

## Core Components
1. **Frontend (Streamlit)**: A stateless UI that communicates with the local `Service Layer` directly during local development, or via HTTP in distributed setups.
2. **Backend API (FastAPI)**: Exposes endpoints securely with API Key authentication.
3. **Services**:
   - `ConversationService`: Manages RAG chat history and streaming text generation.
   - `TutorService`: Generates structured mock quizzes and revision material, saving progress to SQLite.
   - `IngestionService`: Parses PDFs, chunks text, extracts figures, and creates vector embeddings.
4. **Data Layer**:
   - **SQLite**: Stores application metadata, conversation history, extracted figures, and test scores.
   - **ChromaDB**: Persists embedding vectors for semantic similarity searches.
5. **Hybrid Retrieval**: Combines SQLite keyword search (BM25) with ChromaDB semantic search to retrieve the most relevant geology study material chunks.
