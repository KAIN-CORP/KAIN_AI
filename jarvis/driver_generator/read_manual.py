"""Read a local device manual as bounded plain text."""

from pathlib import Path


def read_manual(path: Path, max_chars: int = 20000) -> str:
    if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("For now, use an existing .txt or .md manual file.")
    return path.read_text(encoding="utf-8", errors="replace")[:max_chars]

