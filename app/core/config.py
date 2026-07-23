"""Centralized, environment-backed runtime configuration for GeoGATE AI."""

from functools import lru_cache
import json
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.constants import SQLITE_URL_PREFIX

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _setting_aliases(
    name: str, *legacy_names: str, field_name: str | None = None
) -> AliasChoices:
    """Accept documented variables while letting explicit constructor values win.

    Pydantic Settings merges init values and dotenv values by alias key. Putting
    the model field name first preserves normal ``Settings(field=value)``
    dependency injection even when a `.env` file also defines the variable.
    """
    aliases = [field_name or name.lower(), name]
    if name.lower() not in aliases:
        aliases.append(name.lower())
    aliases.extend(legacy_names)
    return AliasChoices(*aliases)


class Settings(BaseSettings):
    """The single source of runtime configuration for the application.

    Values are read from process environment variables first, then ``.env`` in
    the project root, and finally the documented defaults below. Relative paths
    are always resolved from the project root, so launching from another working
    directory does not change where data is stored.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        enable_decoding=False,
        populate_by_name=True,
        extra="ignore",
    )

    # Application and API
    app_name: str = Field(default="GeoGATE AI", validation_alias=_setting_aliases("APP_NAME"))
    app_env: str = Field(default="development", validation_alias=_setting_aliases("APP_ENV"))
    debug: bool = Field(default=False, validation_alias=_setting_aliases("DEBUG"))
    api_host: str = Field(default="0.0.0.0", validation_alias=_setting_aliases("API_HOST"))
    api_port: int = Field(default=8000, ge=1, le=65535, validation_alias=_setting_aliases("API_PORT"))
    api_v1_prefix: str = Field(default="/api/v1", validation_alias=_setting_aliases("API_V1_PREFIX"))
    api_key: str = Field(default="change_this_in_production", validation_alias=_setting_aliases("API_KEY"))
    log_level: str = Field(default="INFO", validation_alias=_setting_aliases("LOG_LEVEL"))
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://localhost:8000"],
        validation_alias=_setting_aliases("CORS_ORIGINS"),
    )

    # Storage paths
    sqlite_db: Path = Field(default=Path("data/geogate.db"), validation_alias=_setting_aliases("SQLITE_DB"))
    # DATABASE_URL remains supported for existing deployments. SQLITE_DB is the
    # recommended portable setting for new installations.
    database_url: str = Field(
        default="",
        validation_alias=_setting_aliases("DATABASE_URL"),
    )
    upload_dir: Path = Field(default=Path("uploads"), validation_alias=_setting_aliases("UPLOAD_DIR"))
    resources_dir: Path = Field(default=Path("resources"), validation_alias=_setting_aliases("RESOURCES_DIR"))
    log_dir: Path = Field(default=Path("logs"), validation_alias=_setting_aliases("LOG_DIR"))
    chroma_persist_directory: Path = Field(
        default=Path("data/chroma"),
        validation_alias=_setting_aliases(
            "CHROMA_DIR",
            "CHROMA_PERSIST_DIRECTORY",
            field_name="chroma_persist_directory",
        ),
    )
    chroma_collection_name: str = Field(
        default="geogate_ai",
        validation_alias=_setting_aliases("CHROMA_COLLECTION_NAME"),
    )

    # Ingestion
    max_upload_size_mb: int = Field(
        default=25,
        ge=1,
        validation_alias=_setting_aliases("MAX_UPLOAD_SIZE_MB"),
    )
    ingestion_chunk_size: int = Field(
        default=800,
        ge=200,
        validation_alias=_setting_aliases("INGESTION_CHUNK_SIZE"),
    )
    ingestion_chunk_overlap: int = Field(
        default=150,
        ge=0,
        validation_alias=_setting_aliases("INGESTION_CHUNK_OVERLAP"),
    )

    # Models
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias=_setting_aliases("EMBEDDING_MODEL_NAME"),
    )
    reranker_model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        validation_alias=_setting_aliases("RERANKER_MODEL_NAME"),
    )
    llm_provider: str = Field(default="ollama", validation_alias=_setting_aliases("LLM_PROVIDER"))
    ollama_model: str = Field(default="qwen2.5:3b", validation_alias=_setting_aliases("OLLAMA_MODEL"))
    ollama_url: str = Field(default="http://localhost:11434", validation_alias=_setting_aliases("OLLAMA_URL"))
    ollama_timeout: int = Field(
        default=120,
        ge=1,
        validation_alias=_setting_aliases("OLLAMA_TIMEOUT"),
    )

    # Retrieval
    retrieval_top_k: int = Field(
        default=8,
        ge=1,
        le=25,
        validation_alias=_setting_aliases("TOP_K", "RETRIEVAL_TOP_K", field_name="retrieval_top_k"),
    )
    retrieval_candidate_multiplier: int = Field(
        default=5,
        ge=1,
        le=10,
        validation_alias=_setting_aliases("RETRIEVAL_CANDIDATE_MULTIPLIER"),
    )
    retrieval_minimum_relevance_score: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        validation_alias=_setting_aliases(
            "SIMILARITY_THRESHOLD",
            "RETRIEVAL_MINIMUM_RELEVANCE_SCORE",
            field_name="retrieval_minimum_relevance_score",
        ),
    )
    semantic_weight: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        validation_alias=_setting_aliases("SEMANTIC_WEIGHT"),
    )
    keyword_weight: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        validation_alias=_setting_aliases("KEYWORD_WEIGHT"),
    )
    conversation_memory_limit: int = Field(
        default=12,
        ge=2,
        le=100,
        validation_alias=_setting_aliases("CONVERSATION_MEMORY_LIMIT"),
    )

    # Startup diagnostics. This remains enabled by default; the switch is useful
    # for isolated unit tests that do not run local infrastructure.
    startup_validation_enabled: bool = Field(
        default=True,
        validation_alias=_setting_aliases("STARTUP_VALIDATION_ENABLED"),
    )
    startup_validation_timeout: float = Field(
        default=5.0,
        gt=0,
        validation_alias=_setting_aliases("STARTUP_VALIDATION_TIMEOUT"),
    )

    @field_validator(
        "sqlite_db",
        "upload_dir",
        "resources_dir",
        "log_dir",
        "chroma_persist_directory",
        mode="before",
    )
    @classmethod
    def resolve_relative_paths(cls, value: str | Path) -> Path:
        """Resolve all relative filesystem settings from the repository root."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        """Accept either JSON lists or a convenient comma-separated value."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if not isinstance(parsed, list):
                    raise ValueError("CORS_ORIGINS must be a JSON list or comma-separated list.")
                return parsed
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @model_validator(mode="after")
    def configure_database_url(self) -> "Settings":
        """Derive a stable SQLite URL while retaining DATABASE_URL compatibility."""
        if self.database_url:
            if self.database_url.startswith(SQLITE_URL_PREFIX):
                database_path = Path(self.database_url.removeprefix(SQLITE_URL_PREFIX)).expanduser()
                if not database_path.is_absolute():
                    database_path = PROJECT_ROOT / database_path
                self.sqlite_db = database_path
                self.database_url = f"{SQLITE_URL_PREFIX}{database_path}"
            return self

        self.database_url = f"{SQLITE_URL_PREFIX}{self.sqlite_db}"
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Return the configured upload limit in bytes."""
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return one settings object per process after resolving environment values."""
    return Settings()
