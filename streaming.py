"""Memory-safe text streaming helpers for corpora far larger than RAM.

Every generator yields ``(segment, is_first, is_last)`` so that the brain can
put exactly one ``<bos>`` at the start and one ``<eos>`` at the end of each
source document instead of at every internal chunk boundary.
"""

from __future__ import annotations

import os
import random
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

Segment = Tuple[str, bool, bool]

TEXT_EXTENSIONS = (".txt", ".md", ".py", ".js", ".c", ".h", ".cpp", ".java", ".rs", ".go", ".html", ".json", ".csv", ".tex", ".rst")


def _cut_point(block: str) -> int:
    """Index just after the last newline (else space) so chunks end on a boundary."""
    cut = block.rfind("\n")
    if cut <= 0:
        cut = block.rfind(" ")
    return cut + 1 if cut > 0 else len(block)


def iter_text_segments(text: str, chunk_chars: int) -> Iterator[Segment]:
    """Split an in-memory document into boundary-aligned segments."""
    if chunk_chars < 1000:
        raise ValueError("chunk_chars must be at least 1000")
    if len(text) <= chunk_chars:
        if text.strip():
            yield text, True, True
        return
    pieces: List[str] = []
    rest = text
    while len(rest) > chunk_chars:
        cut = _cut_point(rest[:chunk_chars])
        pieces.append(rest[:cut])
        rest = rest[cut:]
    if rest.strip():
        pieces.append(rest)
    for i, piece in enumerate(pieces):
        yield piece, i == 0, i == len(pieces) - 1


def iter_file_segments(path: str, chunk_chars: int, encoding: str = "utf-8") -> Iterator[Segment]:
    """Stream one file in ``chunk_chars`` pieces without loading it fully."""
    if chunk_chars < 1000:
        raise ValueError("chunk_chars must be at least 1000")
    carry = ""
    pending: Optional[str] = None
    first = True
    with open(path, "r", encoding=encoding, errors="replace") as handle:
        while True:
            block = handle.read(chunk_chars)
            if not block:
                break
            block = carry + block
            cut = _cut_point(block)
            segment, carry = block[:cut], block[cut:]
            if not segment.strip():
                continue
            if pending is not None:
                yield pending, first, False
                first = False
            pending = segment
    if carry.strip():
        if pending is not None:
            yield pending, first, False
            first = False
        pending = carry
    if pending is not None:
        yield pending, first, True


def expand_paths(sources: Sequence[str], extensions: Sequence[str] = TEXT_EXTENSIONS) -> List[str]:
    """Resolve files and directories (recursively) into a sorted list of text files."""
    found: List[str] = []
    for source in sources:
        if os.path.isdir(source):
            for root, _, names in os.walk(source):
                for name in names:
                    if name.lower().endswith(tuple(extensions)):
                        found.append(os.path.join(root, name))
        elif os.path.isfile(source):
            found.append(source)
        else:
            raise FileNotFoundError(f"data source not found: {source}")
    return sorted(set(found))


def shuffled(paths: Sequence[str], seed: int) -> List[str]:
    """Deterministically shuffled copy (so repeated passes see different file orders)."""
    order = list(paths)
    random.Random(seed).shuffle(order)
    return order


def sample_text(paths: Iterable[str], max_chars: int, encoding: str = "utf-8") -> str:
    """Read up to ``max_chars`` spread across files; used to bootstrap the tokenizer."""
    if max_chars <= 0:
        return ""
    files = list(paths)
    if not files:
        return ""
    per_file = max(1, max_chars // len(files))
    parts: List[str] = []
    total = 0
    for path in files:
        separator = 1 if parts else 0
        remaining = max_chars - total - separator
        if remaining <= 0:
            break
        with open(path, "r", encoding=encoding, errors="replace") as handle:
            piece = handle.read(min(per_file, remaining))
        if not piece:
            continue
        parts.append(piece)
        total += separator + len(piece)
    return "\n".join(parts)
