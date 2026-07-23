"""Tests for centralized environment configuration and startup diagnostics."""

from pathlib import Path

from app.core.config import PROJECT_ROOT, Settings
from app.core.startup import StartupCheck, validate_startup


class _TagsResponse:
    """Minimal successful Ollama tags response used without a live server."""

    def __init__(self, models: list[str]) -> None:
        self._models = models

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, list[dict[str, str]]]:
        return {"models": [{"name": model} for model in self._models]}


def _settings_with_existing_storage(tmp_path: Path, **overrides: object) -> Settings:
    """Build settings whose local filesystem prerequisites are valid."""
    resources_dir = tmp_path / "resources"
    chroma_dir = tmp_path / "chroma"
    resources_dir.mkdir()
    chroma_dir.mkdir()
    values: dict[str, object] = {
        "resources_dir": resources_dir,
        "chroma_persist_directory": chroma_dir,
        "sqlite_db": tmp_path / "geogate.db",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_defaults_load_without_an_environment_file(monkeypatch):
    """The documented defaults must work when no environment values are present."""
    for variable in (
        "LLM_PROVIDER",
        "OLLAMA_URL",
        "OLLAMA_MODEL",
        "OLLAMA_TIMEOUT",
        "EMBEDDING_MODEL_NAME",
        "RERANKER_MODEL_NAME",
        "TOP_K",
        "SIMILARITY_THRESHOLD",
        "RESOURCES_DIR",
        "CHROMA_DIR",
        "SQLITE_DB",
    ):
        monkeypatch.delenv(variable, raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "ollama"
    assert settings.ollama_url == "http://localhost:11434"
    assert settings.ollama_model == "qwen2.5:3b"
    assert settings.ollama_timeout == 120
    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.reranker_model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert settings.retrieval_top_k == 8
    assert settings.retrieval_minimum_relevance_score == 0.45
    assert settings.resources_dir == PROJECT_ROOT / "resources"
    assert settings.chroma_persist_directory == PROJECT_ROOT / "data" / "chroma"
    assert settings.database_url == f"sqlite:///{PROJECT_ROOT / 'data/geogate.db'}"


def test_environment_variables_override_defaults(monkeypatch, tmp_path):
    """Canonical environment variables must be applied to the centralized settings object."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_URL", "http://ollama.internal:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "180")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "BAAI/bge-base-en-v1.5")
    monkeypatch.setenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-base")
    monkeypatch.setenv("TOP_K", "12")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.6")
    monkeypatch.setenv("RESOURCES_DIR", str(tmp_path / "materials"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "vectors"))
    monkeypatch.setenv("SQLITE_DB", str(tmp_path / "state" / "app.db"))

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "ollama"
    assert settings.ollama_url == "http://ollama.internal:11434"
    assert settings.ollama_model == "llama3.1:8b"
    assert settings.ollama_timeout == 180
    assert settings.embedding_model_name == "BAAI/bge-base-en-v1.5"
    assert settings.reranker_model_name == "BAAI/bge-reranker-base"
    assert settings.retrieval_top_k == 12
    assert settings.retrieval_minimum_relevance_score == 0.6
    assert settings.resources_dir == tmp_path / "materials"
    assert settings.chroma_persist_directory == tmp_path / "vectors"
    assert settings.database_url == f"sqlite:///{tmp_path / 'state/app.db'}"


def test_legacy_environment_names_remain_supported(monkeypatch, tmp_path):
    """Existing deployments can keep their previous variable names during migration."""
    for variable in ("SQLITE_DB", "CHROMA_DIR", "TOP_K", "SIMILARITY_THRESHOLD"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'legacy.db'}")
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "legacy-chroma"))
    monkeypatch.setenv("RETRIEVAL_TOP_K", "6")
    monkeypatch.setenv("RETRIEVAL_MINIMUM_RELEVANCE_SCORE", "0.5")

    settings = Settings(_env_file=None)

    assert settings.database_url == f"sqlite:///{tmp_path / 'legacy.db'}"
    assert settings.chroma_persist_directory == tmp_path / "legacy-chroma"
    assert settings.retrieval_top_k == 6
    assert settings.retrieval_minimum_relevance_score == 0.5


def test_startup_validation_detects_missing_ollama_model(monkeypatch, tmp_path):
    """A reachable Ollama server without the configured model is actionable failure."""
    settings = _settings_with_existing_storage(tmp_path)
    monkeypatch.setattr("app.core.startup.httpx.get", lambda *args, **kwargs: _TagsResponse([]))
    monkeypatch.setattr(
        "app.core.startup._check_embedding_model",
        lambda _: StartupCheck("Embedding Model", True),
    )

    report = validate_startup(settings)

    assert not report.ready
    model_check = report.check("Ollama Model")
    assert not model_check.passed
    assert f"ollama pull {settings.ollama_model}" in model_check.instruction


def test_startup_validation_detects_missing_resources_folder(monkeypatch, tmp_path):
    """A bad RESOURCES_DIR is identified without attempting the RAG startup flow."""
    settings = _settings_with_existing_storage(tmp_path, resources_dir=tmp_path / "missing-resources")
    monkeypatch.setattr(
        "app.core.startup.httpx.get",
        lambda *args, **kwargs: _TagsResponse([settings.ollama_model]),
    )
    monkeypatch.setattr(
        "app.core.startup._check_embedding_model",
        lambda _: StartupCheck("Embedding Model", True),
    )

    report = validate_startup(settings)

    assert not report.ready
    resources_check = report.check("Resources Folder")
    assert not resources_check.passed
    assert "RESOURCES_DIR" in resources_check.instruction


def test_startup_validation_detects_missing_chroma_directory(monkeypatch, tmp_path):
    """A bad CHROMA_DIR is reported rather than silently created during validation."""
    settings = _settings_with_existing_storage(tmp_path, chroma_persist_directory=tmp_path / "missing-chroma")
    monkeypatch.setattr(
        "app.core.startup.httpx.get",
        lambda *args, **kwargs: _TagsResponse([settings.ollama_model]),
    )
    monkeypatch.setattr(
        "app.core.startup._check_embedding_model",
        lambda _: StartupCheck("Embedding Model", True),
    )

    report = validate_startup(settings)

    assert not report.ready
    chroma_check = report.check("ChromaDB")
    assert not chroma_check.passed
    assert "CHROMA_DIR" in chroma_check.instruction
