"""Phase 1 check: memory-safe text streaming + live brain streaming feed.

Run with:
    .\\venv\\Scripts\\python.exe test_phase1_streaming.py

It answers three questions:
  1. Does the chunker put exactly one "start of document" and one "end of
     document" flag around each document, no matter how it is split?
  2. Does streaming a file return exactly the same text it read (nothing lost
     at chunk boundaries)?
  3. Can the Brain actually learn from documents handed over one at a time?
"""

from __future__ import annotations

import os
import tempfile

from core import AutonomousBrain
from streaming import iter_file_segments, iter_text_segments

SENTENCE = "The little robot learned one new word and wrote it down carefully. "


def make_documents() -> list[str]:
    """Three in-memory documents, roughly 24 KB each."""
    return [
        (SENTENCE * 200) + f"\nDocument {index} ends here."
        for index in range(3)
    ]


def check_segmentation() -> bool:
    text = ("A" * 5000) + "\n" + ("B" * 5000)
    segments = list(iter_text_segments(text, 2000))
    firsts = sum(1 for _, is_first, _ in segments if is_first)
    lasts = sum(1 for _, _, is_last in segments if is_last)
    print(f"1. segments={len(segments)} start_flags={firsts} end_flags={lasts}")
    return firsts == 1 and lasts == 1 and len(segments) >= 2


def check_file_round_trip() -> bool:
    text = "\n".join(f"line {i} of the streaming test" for i in range(4000))
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".txt", delete=False, encoding="utf-8"
    )
    try:
        handle.write(text)
        path = handle.name
    finally:
        handle.close()

    try:
        joined = "".join(segment for segment, _, _ in iter_file_segments(path, 4000))
    finally:
        os.unlink(path)
    same = joined == text
    print(f"2. file round-trip identical={same}")
    return same


def check_brain_feed() -> bool:
    try:
        brain = AutonomousBrain.from_preset("tiny")
        report = brain.feed_stream(
            make_documents(), domain="streamtest", epochs=1, chunk_chars=2000
        )
    except Exception as error:  # noqa: BLE001 - report, never crash the suite
        print(f"3. brain feed could not run: {type(error).__name__}: {error}")
        return False

    tokens = getattr(report, "tokens", None)
    if tokens is None:
        tokens = getattr(report, "tokens_seen", 0)
    print(f"3. brain fed tokens={tokens} report={report}")
    return bool(tokens)


def main() -> int:
    results = [check_segmentation(), check_file_round_trip(), check_brain_feed()]
    passed = all(results)
    print(f"PHASE 1 STREAMING: {'PASS' if passed else 'FAIL'} ({results})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
