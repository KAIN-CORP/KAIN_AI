"""Deterministic quality checks and optional teacher grading."""

from __future__ import annotations

import hashlib
from typing import Callable


def filter_samples(samples: list[str], grader: Callable[[str], int] | None = None) -> list[str]:
    kept: list[str] = []
    seen: set[str] = set()
    for sample in samples:
        clean = " ".join(sample.split())
        if len(clean) < 20:
            continue
        digest = hashlib.sha256(clean.casefold().encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        if grader is not None and not 4 <= grader(clean) <= 5:
            continue
        kept.append(clean)
    return kept

