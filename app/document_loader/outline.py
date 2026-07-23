"""Small, deterministic heading heuristics shared by plain-text extractors."""

import re

DEFAULT_CONTEXT = "Unspecified"
_CHAPTER_PATTERN = re.compile(r"^(?:chapter|unit)\s+(?:\d+|[ivxlcdm]+)\b.*", re.IGNORECASE)
_SECTION_PATTERN = re.compile(r"^(?:section|\d+(?:\.\d+)+)\b.*", re.IGNORECASE)


class OutlineTracker:
    """Maintain the latest chapter and section while iterating source content."""

    def __init__(self) -> None:
        self.chapter = DEFAULT_CONTEXT
        self.section = DEFAULT_CONTEXT

    def update_from_heading(self, heading: str, level: int | None = None) -> None:
        """Update hierarchy using explicit heading levels or a conservative heuristic."""
        candidate = " ".join(heading.split()).strip()
        if not candidate:
            return
        if level == 1 or _CHAPTER_PATTERN.match(candidate):
            self.chapter = candidate
            self.section = DEFAULT_CONTEXT
        elif level is not None or _SECTION_PATTERN.match(candidate):
            self.section = candidate

    def update_from_text(self, text: str) -> None:
        """Infer context only from heading-looking lines near the start of a page."""
        for line in text.splitlines()[:5]:
            candidate = " ".join(line.split())
            if len(candidate) > 120:
                continue
            if _CHAPTER_PATTERN.match(candidate):
                self.update_from_heading(candidate, level=1)
            elif _SECTION_PATTERN.match(candidate):
                self.update_from_heading(candidate, level=2)
