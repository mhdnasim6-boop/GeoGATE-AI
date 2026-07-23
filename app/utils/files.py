"""Safe filesystem helpers shared by future bounded contexts."""

from pathlib import Path


def ensure_directory(path: Path) -> Path:
    """Create a directory tree when absent and return the resolved path."""
    path.mkdir(parents=True, exist_ok=True)
    return path
