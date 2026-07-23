"""Dedicated, correlated diagnostic logs for the in-process chat pipeline."""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import Settings


_TURN_ID: ContextVar[str | None] = ContextVar("geogate_chat_turn_id", default=None)
_RETRIEVAL_DIAGNOSTICS: ContextVar[dict[str, Any] | None] = ContextVar(
    "geogate_retrieval_diagnostics", default=None
)
_CHAT_LOGGER_NAME = "geogate.pipeline.chat"
_RETRIEVAL_LOGGER_NAME = "geogate.pipeline.retrieval"
_FORMATTER = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")


@dataclass(frozen=True)
class ChatTurnContext:
    """Context-variable reset tokens for one streamed chat request."""

    turn_id_token: Token[str | None]
    retrieval_diagnostics_token: Token[dict[str, Any] | None]


def begin_chat_turn() -> ChatTurnContext:
    """Attach a unique identifier to all logs emitted for one submitted question."""
    return ChatTurnContext(
        turn_id_token=_TURN_ID.set(str(uuid4())),
        retrieval_diagnostics_token=_RETRIEVAL_DIAGNOSTICS.set({}),
    )


def end_chat_turn(context: ChatTurnContext) -> None:
    """Remove the request-local identifier once a streamed turn is complete."""
    _RETRIEVAL_DIAGNOSTICS.reset(context.retrieval_diagnostics_token)
    _TURN_ID.reset(context.turn_id_token)


def record_retrieval_diagnostics(**details: Any) -> None:
    """Preserve retrieval outcomes for the RAG fallback decision in this chat turn."""
    diagnostics = dict(_RETRIEVAL_DIAGNOSTICS.get() or {})
    diagnostics.update(details)
    _RETRIEVAL_DIAGNOSTICS.set(diagnostics)


def get_retrieval_diagnostics() -> dict[str, Any]:
    """Return a copy of the current turn's retrieval-only diagnostic state."""
    return dict(_RETRIEVAL_DIAGNOSTICS.get() or {})


def configure_pipeline_logging(settings: Settings) -> tuple[logging.Logger, logging.Logger]:
    """Create the dedicated chat and retrieval files independently of root logging.

    Streamlit invokes backend objects in-process and does not necessarily execute
    FastAPI's logging setup, so these handlers are self-contained by design.
    """
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    chat_logger = _configure_file_logger(_CHAT_LOGGER_NAME, settings.log_dir / "chat_pipeline.log")
    retrieval_logger = _configure_file_logger(_RETRIEVAL_LOGGER_NAME, settings.log_dir / "retrieval.log")
    return chat_logger, retrieval_logger


def get_chat_pipeline_logger(settings: Settings) -> logging.Logger:
    """Return the logger that records end-to-end chat and RAG stages."""
    return configure_pipeline_logging(settings)[0]


def get_retrieval_logger(settings: Settings) -> logging.Logger:
    """Return the logger that records semantic, lexical, and fusion evidence."""
    return configure_pipeline_logging(settings)[1]


def log_pipeline_event(logger: logging.Logger, stage: str, **details: Any) -> None:
    """Write a machine-readable event while retaining an easy-to-scan stage name."""
    payload = {"turn_id": _TURN_ID.get(), **details}
    logger.info("%s | %s", stage, json.dumps(payload, ensure_ascii=False, default=str, sort_keys=True))


def _configure_file_logger(name: str, path: Path) -> logging.Logger:
    """Attach exactly one rotating handler for a concrete absolute log path."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    resolved_path = path.resolve()
    for handler in logger.handlers:
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == resolved_path:
            return logger

    handler = RotatingFileHandler(
        resolved_path,
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(_FORMATTER)
    logger.addHandler(handler)
    return logger
