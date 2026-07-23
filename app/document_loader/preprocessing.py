"""Deterministic text normalization that preserves useful paragraph boundaries."""

import re
import unicodedata

_HORIZONTAL_WHITESPACE = re.compile(r"[^\S\r\n]+")
_EXCESSIVE_BLANK_LINES = re.compile(r"\n{3,}")


class TextPreprocessor:
    """Normalize extracted text before chunking without changing its meaning."""

    def clean(self, text: str) -> str:
        """Remove control characters and normalize whitespace to stable paragraph text."""
        normalized = unicodedata.normalize("NFKC", text).replace("\x00", "")
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        lines = [_HORIZONTAL_WHITESPACE.sub(" ", line).strip() for line in normalized.split("\n")]
        return _EXCESSIVE_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()
