# Configuration Reference

GeoGATE AI reads its settings from environment variables, with `.env` in the project root as a convenience for local development. Process environment variables take precedence over `.env`. Copy `.env.example` to `.env` to begin.

If a setting is not provided, GeoGATE AI uses the default listed below. Relative paths are resolved from the project root, while absolute paths work unchanged. Existing deployments can continue to use the legacy aliases shown in the final section.

## Application and API

| Variable | Purpose | Default | Example |
| --- | --- | --- | --- |
| `APP_NAME` | Name shown by the API. | `GeoGATE AI` | `APP_NAME=GeoGATE AI` |
| `APP_ENV` | Environment label used in logs and health responses. | `development` | `APP_ENV=production` |
| `DEBUG` | Enables FastAPI debug mode. | `false` | `DEBUG=true` |
| `API_HOST` | Interface used by the ASGI server command. | `0.0.0.0` | `API_HOST=127.0.0.1` |
| `API_PORT` | API port number. | `8000` | `API_PORT=8080` |
| `API_V1_PREFIX` | Prefix for API routes. | `/api/v1` | `API_V1_PREFIX=/api/v1` |
| `API_KEY` | API key expected by protected endpoints. | `change_this_in_production` | `API_KEY=use-a-long-random-secret` |
| `LOG_LEVEL` | Minimum log level. | `INFO` | `LOG_LEVEL=WARNING` |
| `CORS_ORIGINS` | Allowed web origins; use comma-separated URLs or a JSON list. | `http://localhost:8501,http://localhost:8000` | `CORS_ORIGINS=https://geogate.example.com` |

## Models

| Variable | Purpose | Default | Example |
| --- | --- | --- | --- |
| `LLM_PROVIDER` | LLM provider selected by the application. | `ollama` | `LLM_PROVIDER=ollama` |
| `OLLAMA_URL` | Base URL of the Ollama server. | `http://localhost:11434` | `OLLAMA_URL=http://ollama.internal:11434` |
| `OLLAMA_MODEL` | Installed Ollama model used for generation. | `qwen2.5:3b` | `OLLAMA_MODEL=llama3.1:8b` |
| `OLLAMA_TIMEOUT` | Generation request timeout in seconds. | `120` | `OLLAMA_TIMEOUT=180` |
| `EMBEDDING_MODEL_NAME` | Sentence Transformers embedding model. | `sentence-transformers/all-MiniLM-L6-v2` | `EMBEDDING_MODEL_NAME=BAAI/bge-base-en-v1.5` |
| `RERANKER_MODEL_NAME` | Cross-encoder reranker model. | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `RERANKER_MODEL_NAME=BAAI/bge-reranker-base` |

After changing `OLLAMA_MODEL`, install it on the host with `ollama pull <model>`. The startup check loads the selected embedding model; on a fresh machine it may download it to the normal Sentence Transformers cache.

## Retrieval and ingestion

| Variable | Purpose | Default | Example |
| --- | --- | --- | --- |
| `TOP_K` | Number of final retrieval results. | `8` | `TOP_K=12` |
| `SIMILARITY_THRESHOLD` | Minimum accepted relevance score from `0` to `1`. | `0.45` | `SIMILARITY_THRESHOLD=0.55` |
| `RETRIEVAL_CANDIDATE_MULTIPLIER` | Multiplier for candidates considered before final retrieval selection. | `5` | `RETRIEVAL_CANDIDATE_MULTIPLIER=4` |
| `SEMANTIC_WEIGHT` | Weight assigned to vector relevance. | `0.65` | `SEMANTIC_WEIGHT=0.7` |
| `KEYWORD_WEIGHT` | Weight assigned to keyword relevance. | `0.35` | `KEYWORD_WEIGHT=0.3` |
| `CONVERSATION_MEMORY_LIMIT` | Number of recent messages retained per conversation. | `12` | `CONVERSATION_MEMORY_LIMIT=20` |
| `MAX_UPLOAD_SIZE_MB` | Largest permitted upload in megabytes. | `25` | `MAX_UPLOAD_SIZE_MB=50` |
| `INGESTION_CHUNK_SIZE` | Target chunk size used during document ingestion. | `800` | `INGESTION_CHUNK_SIZE=1000` |
| `INGESTION_CHUNK_OVERLAP` | Character overlap between adjacent chunks. | `150` | `INGESTION_CHUNK_OVERLAP=200` |

## Paths and persistence

| Variable | Purpose | Default | Example |
| --- | --- | --- | --- |
| `RESOURCES_DIR` | Folder scanned for study materials. The folder must exist at startup. | `resources` | `RESOURCES_DIR=/srv/geogate/materials` |
| `CHROMA_DIR` | Existing, writable persistent ChromaDB folder. | `data/chroma` | `CHROMA_DIR=/var/lib/geogate/chroma` |
| `SQLITE_DB` | SQLite database file. Parent folders are created when writable. | `data/geogate.db` | `SQLITE_DB=/var/lib/geogate/geogate.db` |
| `DATABASE_URL` | Legacy SQLite URL override. It takes precedence over `SQLITE_DB`; only `sqlite:///` URLs are supported. | Unset | `DATABASE_URL=sqlite:///data/geogate.db` |
| `UPLOAD_DIR` | Folder used for uploaded source files. | `uploads` | `UPLOAD_DIR=/var/lib/geogate/uploads` |
| `LOG_DIR` | Folder for application log files. | `logs` | `LOG_DIR=/var/log/geogate` |
| `CHROMA_COLLECTION_NAME` | Chroma collection containing document vectors. | `geogate_ai` | `CHROMA_COLLECTION_NAME=geogate_production` |

## Startup validation

| Variable | Purpose | Default | Example |
| --- | --- | --- | --- |
| `STARTUP_VALIDATION_ENABLED` | Runs dependency checks before services begin. Keep enabled outside isolated tests. | `true` | `STARTUP_VALIDATION_ENABLED=false` |
| `STARTUP_VALIDATION_TIMEOUT` | Seconds allowed for the Ollama reachability check. | `5` | `STARTUP_VALIDATION_TIMEOUT=10` |

With validation enabled, startup checks Ollama connectivity and the configured model, the Chroma directory, SQLite access, the resources directory, and the embedding model. Failures are shown in an actionable report rather than a Python traceback. To prepare a new host, create the configured `RESOURCES_DIR` and `CHROMA_DIR`, ensure the SQLite parent is writable, start Ollama, and pull `OLLAMA_MODEL`.

## Backward-compatible aliases

The following old variable names remain accepted so an existing installation does not need an immediate migration:

| Legacy variable | Purpose | Default | Example | Preferred variable |
| --- | --- | --- | --- | --- |
| `CHROMA_PERSIST_DIRECTORY` | Previous Chroma persistence-folder name. | Unset | `CHROMA_PERSIST_DIRECTORY=data/chroma` | `CHROMA_DIR` |
| `RETRIEVAL_TOP_K` | Previous final-result count name. | Unset | `RETRIEVAL_TOP_K=8` | `TOP_K` |
| `RETRIEVAL_MINIMUM_RELEVANCE_SCORE` | Previous relevance threshold name. | Unset | `RETRIEVAL_MINIMUM_RELEVANCE_SCORE=0.45` | `SIMILARITY_THRESHOLD` |
