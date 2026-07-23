"""Application-owned citation formatting for grounded RAG answers."""

from __future__ import annotations

from dataclasses import dataclass
import re

from app.retrieval.models import RetrievedChunk


_MODEL_CITATION_HEADING = re.compile(
    r"(?im)^\s*(?:sources?|citations?|references?)\s*:?\s*$"
)
_STREAM_LOOKBEHIND = len("\nReferences:\n")


@dataclass(frozen=True)
class CitationPostprocessingResult:
    """The explanation retained from the model and the citations owned by the application."""

    explanation: str
    citation_block: str

    @property
    def answer(self) -> str:
        """Return the display-ready explanation followed by canonical citations."""
        return f"{self.explanation}\n\n{self.citation_block}".strip()


class CitationStreamFilter:
    """Yield explanation text while withholding a terminal model citation section."""

    def __init__(self) -> None:
        self._buffer = ""
        self._in_citation_block = False

    def feed(self, token: str) -> str:
        """Return only safe explanation text from one model-stream token."""
        if self._in_citation_block:
            return ""
        self._buffer += token
        heading = _MODEL_CITATION_HEADING.search(self._buffer)
        if heading:
            self._in_citation_block = True
            explanation = self._buffer[: heading.start()].rstrip()
            self._buffer = ""
            return explanation

        safe_length = max(0, len(self._buffer) - _STREAM_LOOKBEHIND)
        explanation = self._buffer[:safe_length]
        self._buffer = self._buffer[safe_length:]
        return explanation

    def finish(self) -> str:
        """Flush the remaining explanation after the model stream completes."""
        if self._in_citation_block:
            return ""
        explanation, self._buffer = self._buffer, ""
        return explanation


def postprocess_grounded_response(
    raw_response: str, chunks: list[RetrievedChunk]
) -> CitationPostprocessingResult:
    """Discard a terminal model citation section and append canonical source metadata."""
    return CitationPostprocessingResult(
        explanation=strip_model_citation_block(raw_response),
        citation_block=build_citation_block(chunks),
    )


def strip_model_citation_block(raw_response: str) -> str:
    """Remove a terminal Sources/Citations/References section emitted by the model.

    The model is instructed not to emit citations, but this keeps its formatting
    choices from leaking into the final answer when it does so anyway.  Inline
    explanation text is preserved; only an explicit citation-section heading
    starts application normalization.
    """
    response = raw_response.strip()
    headings = list(_MODEL_CITATION_HEADING.finditer(response))
    if not headings:
        return response
    return response[: headings[-1].start()].rstrip()


def build_citation_block(chunks: list[RetrievedChunk]) -> str:
    """Build the standardized citation block exclusively from retrieved metadata."""
    entries: list[str] = ["Sources"]
    for index, chunk in enumerate(chunks, start=1):
        page_label = "Slide/Page" if chunk.source_type.casefold() in {"ppt", "pptx"} else "Page"
        entries.extend(
            [
                "",
                f"{index}.",
                "",
                "Book:",
                chunk.book_name,
                "",
                "Chapter:",
                chunk.chapter or "Unspecified",
                "",
                f"{page_label}:",
                str(chunk.page_number),
                "",
                "Confidence:",
                confidence_label(chunk),
            ]
        )
    return "\n".join(entries).strip()


def confidence_label(chunk: RetrievedChunk) -> str:
    """Classify confidence from retrieval scores, never from model output."""
    score = chunk.hybrid_score
    if score <= 0:
        score = max(chunk.semantic_score, chunk.keyword_score)
    if score >= 0.80:
        return "High"
    if score >= 0.60:
        return "Medium"
    return "Low"
