"""Normalize structured sensor observations into bounded plain text."""

import json


def summarize_state(state: dict, max_chars: int = 2000) -> str:
    safe = {str(key)[:80]: value for key, value in list(state.items())[:50]}
    return json.dumps(safe, ensure_ascii=False, default=str)[:max_chars]

