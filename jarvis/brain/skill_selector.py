"""Pick only explicitly registered skills using simple keyword matching."""

import json
from pathlib import Path


def select_skill(goal: str, library_path: Path) -> dict | None:
    try:
        skills = json.loads(library_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    words = set(goal.lower().split())
    ranked = [(len(words & set(item.get("keywords", []))), item) for item in skills if item.get("enabled", False)]
    score, match = max(ranked, key=lambda pair: pair[0], default=(0, None))
    return match if score else None

