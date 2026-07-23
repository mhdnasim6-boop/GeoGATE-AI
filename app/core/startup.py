"""Friendly, dependency-aware startup validation for GeoGATE AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import tempfile

import httpx

from app.core.config import Settings
from app.core.constants import SQLITE_URL_PREFIX


@dataclass(frozen=True)
class StartupCheck:
    """One human-readable startup prerequisite and its outcome."""

    name: str
    passed: bool
    message: str = ""
    instruction: str = ""

    @property
    def status_line(self) -> str:
        """Return the concise line shown in the startup report."""
        return f"{'✓' if self.passed else '✗'} {self.name}"


@dataclass(frozen=True)
class StartupReport:
    """The complete result of validating a configured application environment."""

    checks: tuple[StartupCheck, ...]

    @property
    def ready(self) -> bool:
        """Whether every prerequisite was satisfied."""
        return all(check.passed for check in self.checks)

    @property
    def failures(self) -> tuple[StartupCheck, ...]:
        """Return only failed checks, retaining report order."""
        return tuple(check for check in self.checks if not check.passed)

    def check(self, name: str) -> StartupCheck:
        """Return a named check; primarily useful to callers and tests."""
        return next(check for check in self.checks if check.name == name)

    def render(self) -> str:
        """Format an actionable report without exposing exception tracebacks."""
        lines = ["----------------------------------------", "GeoGATE AI Startup Check"]
        lines.extend(check.status_line for check in self.checks)

        if self.ready:
            lines.extend(["System Ready", "----------------------------------------"])
            return "\n".join(lines)

        lines.extend(["System Startup Failed", "----------------------------------------", "", "Fix the following issues:"])
        for check in self.failures:
            lines.append(f"- {check.name}: {check.message}")
            if check.instruction:
                lines.append(f"  Fix: {check.instruction}")
        lines.append("----------------------------------------")
        return "\n".join(lines)


def _ollama_model_names(payload: object) -> set[str]:
    """Extract model identifiers from Ollama's documented ``/api/tags`` shape."""
    if not isinstance(payload, dict):
        return set()
    models = payload.get("models", [])
    if not isinstance(models, list):
        return set()
    return {
        str(model[name])
        for model in models
        if isinstance(model, dict)
        for name in ("name", "model")
        if model.get(name)
    }


def _check_ollama(settings: Settings) -> tuple[StartupCheck, StartupCheck]:
    """Check one Ollama response for both connectivity and the selected model."""
    if settings.llm_provider.lower() != "ollama":
        return (
            StartupCheck("Ollama Server", True, "Not required by the configured LLM provider."),
            StartupCheck("Ollama Model", True, "Not required by the configured LLM provider."),
        )

    tags_url = f"{settings.ollama_url.rstrip('/')}/api/tags"
    try:
        response = httpx.get(tags_url, timeout=settings.startup_validation_timeout)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return (
            StartupCheck(
                "Ollama Server",
                False,
                f"Cannot reach Ollama at {settings.ollama_url}.",
                "Start Ollama with `ollama serve` (or the Ollama desktop app), then verify OLLAMA_URL.",
            ),
            StartupCheck(
                "Ollama Model",
                False,
                "Skipped because the Ollama server is unavailable.",
                "Start Ollama first, then run `ollama pull " + settings.ollama_model + "`.",
            ),
        )

    model_names = _ollama_model_names(payload)
    server_check = StartupCheck("Ollama Server", True)
    if settings.ollama_model in model_names:
        return server_check, StartupCheck("Ollama Model", True)
    return (
        server_check,
        StartupCheck(
            "Ollama Model",
            False,
            f"The configured model '{settings.ollama_model}' is not installed.",
            f"Run `ollama pull {settings.ollama_model}` and restart GeoGATE AI.",
        ),
    )


def _check_chroma_directory(settings: Settings) -> StartupCheck:
    """Confirm Chroma's configured persistent directory already exists and is usable."""
    directory = settings.chroma_persist_directory
    try:
        directory_exists = directory.exists() and directory.is_dir()
    except OSError:
        directory_exists = False
    if not directory_exists:
        return StartupCheck(
            "ChromaDB",
            False,
            f"Chroma directory '{directory}' does not exist.",
            "Create it (for example, `mkdir -p " + str(directory) + "`) or set CHROMA_DIR.",
        )
    try:
        with tempfile.NamedTemporaryFile(dir=directory):
            pass
    except OSError:
        return StartupCheck(
            "ChromaDB",
            False,
            f"Chroma directory '{directory}' is not writable.",
            "Grant write access or set CHROMA_DIR to a writable directory.",
        )
    return StartupCheck("ChromaDB", True)


def _sqlite_path(database_url: str) -> Path:
    """Parse the intentionally supported SQLite URL form into a filesystem path."""
    if not database_url.startswith(SQLITE_URL_PREFIX):
        raise ValueError("Only sqlite:/// database URLs are supported.")
    return Path(database_url.removeprefix(SQLITE_URL_PREFIX))


def _check_sqlite_database(settings: Settings) -> StartupCheck:
    """Test a connection without changing the database schema."""
    try:
        database_path = _sqlite_path(settings.database_url)
        database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(database_path)
        try:
            connection.execute("SELECT 1")
        finally:
            connection.close()
    except (OSError, sqlite3.Error, ValueError):
        return StartupCheck(
            "SQLite",
            False,
            f"SQLite database '{settings.database_url}' is not accessible.",
            "Check the path and permissions, or set SQLITE_DB to a writable database file.",
        )
    return StartupCheck("SQLite", True)


def _check_resources_directory(settings: Settings) -> StartupCheck:
    """Ensure auto-indexing has a real resources folder to scan."""
    directory = settings.resources_dir
    try:
        directory_exists = directory.exists() and directory.is_dir()
    except OSError:
        directory_exists = False
    if not directory_exists:
        return StartupCheck(
            "Resources Folder",
            False,
            f"Resources directory '{directory}' does not exist.",
            "Create it and add study materials, or set RESOURCES_DIR to the correct folder.",
        )
    return StartupCheck("Resources Folder", True)


def _check_embedding_model(settings: Settings) -> StartupCheck:
    """Load the configured embedding model once to verify it is usable.

    Sentence Transformers uses its normal cache/download behaviour here. A fresh
    installation may therefore download the model during this first preflight.
    """
    try:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(settings.embedding_model_name)
    except Exception:
        return StartupCheck(
            "Embedding Model",
            False,
            f"Embedding model '{settings.embedding_model_name}' could not be loaded.",
            "Check EMBEDDING_MODEL_NAME, internet/cache access, and install dependencies with `pip install -r requirements.txt`.",
        )
    return StartupCheck("Embedding Model", True)


def validate_startup(settings: Settings) -> StartupReport:
    """Validate configured dependencies and return a report without exiting."""
    ollama_server, ollama_model = _check_ollama(settings)
    return StartupReport(
        checks=(
            ollama_server,
            ollama_model,
            _check_chroma_directory(settings),
            _check_sqlite_database(settings),
            _check_resources_directory(settings),
            _check_embedding_model(settings),
        )
    )


def run_startup_validation(settings: Settings) -> StartupReport:
    """Print and return the startup report without raising a traceback."""
    report = validate_startup(settings)
    print(report.render(), flush=True)
    return report
