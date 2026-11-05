"""Small YAML subset reader for project configuration files."""

from __future__ import annotations

import json
from pathlib import Path


def _scalar(raw: str):
    value = raw.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"null", "~"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return [_scalar(part) for part in inner.split(",")]
    if value[:1] in {"'", '"'} and value[-1:] == value[:1]:
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def load_config(path: Path) -> dict:
    """Parse indented mappings, inline lists, and scalar values used in configs/."""
    root: dict = {}
    parents: list[tuple[int, dict]] = [(-1, root)]
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, raw in enumerate(lines):
        clean = raw.split("#", 1)[0].rstrip()
        if not clean.strip() or ":" not in clean:
            continue
        indent = len(clean) - len(clean.lstrip())
        key, value = clean.strip().split(":", 1)
        while parents and indent <= parents[-1][0]:
            parents.pop()
        target = parents[-1][1]
        if value.strip():
            target[key.strip()] = _scalar(value)
        else:
            child: dict = {}
            target[key.strip()] = child
            parents.append((indent, child))
    return root

