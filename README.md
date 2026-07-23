# GeoGATE AI

GeoGATE AI is an intelligent, grounded RAG (Retrieval-Augmented Generation) assistant tailored specifically for the GATE Geology curriculum. By combining state-of-the-art vector search (ChromaDB) with robust keyword search (BM25), it reliably answers queries while maintaining 100% adherence to ingested textbooks.

Beyond Q&A, GeoGATE AI operates as an active tutor, generating mock quizzes, interactive flashcards, and comprehensive chapter summaries based solely on the official study material.

## Features

- **Grounded Q&A**: Every answer includes the source book, chapter, page number, and confidence score. If information is missing, the AI strictly declines to answer.
- **Tutor Module**: Dynamic MCQ mock tests, flashcards, and revision notes generated from retrieved study material.
- **Visual Learning**: Automatically extracts and displays educational diagrams and textbook figures alongside responses.
- **Auto-Indexing**: Simply drop your PDFs, DOCXs, PPTXs, and TXTs into the `resources/` folder. The system will automatically chunk, embed, and index them into ChromaDB on startup.
- **Hybrid Search**: Fuses Semantic Vector Search (BAAI/bge) with traditional keyword search (BM25), then reranks the results for maximum accuracy.
- **Ollama Integration**: Natively supports local, privacy-first LLMs like `qwen2.5:3b` or `llama3.1:8b` via Ollama.

## Documentation Overview

Our documentation is split into targeted guides:

- [Deployment Guide](docs/deployment_guide.md): Instructions for hosting GeoGATE AI on Linux servers using Docker Compose.
- [Architecture](docs/architecture.md): High-level system design diagram and component explanations.
- [API Documentation](docs/api_documentation.md): Endpoints, authentication details, and error handling for the FastAPI backend.
- [Developer Guide](docs/developer_guide.md): Environment setup, testing, and contribution instructions for developers.

## Quick Start (Local Development)

### Prerequisites
- Python 3.12+
- [Ollama](https://ollama.com/) (Required for local LLM generation)

### Installation
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` (or `.env.production.example` to `.env.production`)

### Local LLM Setup
GeoGATE AI uses Ollama to run the reasoning engine locally. By default, it uses `qwen2.5:3b` for efficient local development on resource-constrained hardware (e.g., M1 Mac with 8 GB RAM).

1. Install Ollama and start the service.
2. Pull the default model:
```bash
ollama pull qwen2.5:3b
```

To use a larger model like `llama3.1:8b`, set `OLLAMA_MODEL=llama3.1:8b` in your `.env` file and pull the corresponding model:
```bash
ollama pull llama3.1:8b
```

## Configuration

All runtime settings come from environment variables. Copy `.env.example` to `.env`; values in the operating-system environment take precedence, which lets the same source tree run in development and production without code changes. GeoGATE AI uses the `.env.example` defaults when a variable is absent.

Change the Ollama model by setting `OLLAMA_MODEL`, then pull that exact model before starting the app. For example, use `OLLAMA_MODEL=llama3.1:8b` and run `ollama pull llama3.1:8b`. Set `OLLAMA_URL` when Ollama runs on another host, and set `OLLAMA_TIMEOUT` for slower hardware.

Change the embedding model with `EMBEDDING_MODEL_NAME` and the reranker with `RERANKER_MODEL_NAME`. The startup check loads the selected embedding model so an invalid or unavailable model is reported before indexing or chat starts.

Tune retrieval through `TOP_K` (the number of results returned) and `SIMILARITY_THRESHOLD` (the minimum relevance score from `0` to `1`). These settings are read centrally and retain the prior `RETRIEVAL_TOP_K` and `RETRIEVAL_MINIMUM_RELEVANCE_SCORE` names for existing installations.

Relocate study materials with `RESOURCES_DIR`. Relative paths are resolved from the project root; absolute paths are also supported. `CHROMA_DIR` and `SQLITE_DB` similarly relocate persistent vector and SQLite storage.

For separate development and production models, keep environment-specific files outside version control, for example `.env.development` with `qwen2.5:3b` and `.env.production` with `llama3.1:8b`, then inject the appropriate values when starting the process or container. Pull each configured Ollama model on the machine that runs it.

The full variable reference, defaults, examples, legacy aliases, and startup-check fixes are in [Configuration Reference](docs/configuration.md).

### Adding Study Materials
1. Place any supported documents (PDF, DOCX, PPTX, TXT) into the `resources/` folder.
2. The application will automatically detect and index them upon starting.

### Running the Application
To run the full stack locally:
```bash
# Terminal 1: Start the Backend API
uvicorn main:app --reload

# Terminal 2: Start the Frontend UI
streamlit run app.py
```

## Production Deployment
Please refer to the [Deployment Guide](docs/deployment_guide.md) for running the stack with Docker Compose.

<img width="2874" height="1714" alt="image" src="https://github.com/user-attachments/assets/d21b4117-99c9-4797-8658-d19635e1833d" />
<img width="2880" height="1722" alt="image" src="https://github.com/user-attachments/assets/c4fd9386-c7e2-49b2-8e36-4119bb7dd1c0" />
<img width="2878" height="1720" alt="image" src="https://github.com/user-attachments/assets/9f914ad0-c99d-4479-a4c1-44091477e775" />


