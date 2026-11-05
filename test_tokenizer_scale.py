"""Round-trip and measured throughput check for the project tokenizer."""

from __future__ import annotations

import time

from tokenizer import DynamicTokenizer


def test_round_trip_varied_text_including_empty_whitespace_and_unicode() -> None:
    tokenizer = DynamicTokenizer(learn_merges=False, add_new_chars=False)
    for text in ("", "  \t\n", "hello world", "café 東京 🌍", "line1\r\nline2"):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_tokenizer_processes_a_50_mb_stream_at_measured_speed() -> None:
    tokenizer = DynamicTokenizer(learn_merges=False, add_new_chars=False, cache_limit=0)
    chunk = ("A short public-domain style sample with numbers 123 and unicode café.\n" * 1024)
    chunk_bytes = len(chunk.encode("utf-8"))
    chunk_count = (50 * 1024 * 1024 + chunk_bytes - 1) // chunk_bytes
    processed = 0
    started = time.perf_counter()
    checksum = 0
    for _ in range(chunk_count):
        checksum += len(tokenizer.encode(chunk))
        processed += chunk_bytes
    elapsed = time.perf_counter() - started
    mib_per_second = processed / (1024 * 1024) / elapsed
    assert processed >= 50 * 1024 * 1024
    assert checksum > 0
    # The generous floor catches pathological regressions while allowing CPU laptops.
    assert mib_per_second >= 0.5, f"50 MB tokenization was too slow: {mib_per_second:.2f} MiB/s"
