# Developer Guide

Welcome to the GeoGATE AI development team. This guide explains how to set up your local environment and contribute to the project.

## Local Setup

### 1. Python Environment
Requires Python 3.12+.
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configuration
Copy the `.env.example` file:
```bash
cp .env.example .env
```

### 3. LLM Model Configuration
By default, the project uses `qwen2.5:3b` as the Ollama model for efficient local runs on machines with limited RAM (e.g. M1 Mac with 8 GB RAM).

To customize the Ollama behavior, define the following variables in `.env`:
- `OLLAMA_MODEL`: Target model (e.g., `qwen2.5:3b`, `llama3.1:8b`).
- `OLLAMA_URL`: Connection URL (default `http://localhost:11434`).
- `OLLAMA_TIMEOUT`: Generation timeout in seconds (default `120`).

### 3. Running Locally
Run the FastAPI backend:
```bash
uvicorn main:app --reload
```

Run the Streamlit frontend:
```bash
streamlit run app.py
```

## Testing
The project uses `pytest` for all unit and integration tests.
```bash
pytest
```

## Architecture Principles
- **Dependency Injection**: Services (e.g., `ChatService`, `TutorService`) are instantiated in `app/frontend/chat_runtime.py` and pass dependencies down. Do not instantiate singletons deep in the modules.
- **Fail Gracefully**: If the LLM is down, use mock fallbacks (see `SafeFallbackLLM` and mock responses in `TutorService`).
- **Strict Typing**: Use Python type hints (`-> list[MCQ]`) and Pydantic models extensively to guarantee structure.

## Adding Features
1. Create models in `app/models/`.
2. Update SQLite schema idempotently in `app/database/sqlite.py`.
3. Add business logic in `app/services/`.
4. Update UI in `app/frontend/streamlit_app.py`.
5. Write tests in `tests/`.
