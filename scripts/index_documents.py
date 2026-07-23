"""Index all ingested chunks into the configured local Chroma collection.

Run from the project root after document ingestion:
    python -m scripts.index_documents
"""

import json

from app.rag.factory import RAGComponents


def main() -> None:
    """Generate embeddings and idempotently upsert every stored chunk into ChromaDB."""
    components = RAGComponents()
    result = components.embedding_pipeline.index_all()
    print(json.dumps(result.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
