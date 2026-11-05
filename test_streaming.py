"""Checks for corpus streaming and tokenizer bootstrap sampling limits."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streaming import sample_text


class StreamingTests(unittest.TestCase):
    def test_sample_text_never_exceeds_character_limit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-streaming-sample-") as tmp:
            first = Path(tmp) / "first.txt"
            second = Path(tmp) / "second.txt"
            first.write_text("abcdefghij", encoding="utf-8")
            second.write_text("klmnopqrst", encoding="utf-8")

            sample = sample_text([str(first), str(second)], 7)

        self.assertLessEqual(len(sample), 7)
        self.assertEqual(sample, "abc\nklm")

    def test_zero_sample_limit_reads_no_text(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-streaming-empty-") as tmp:
            source = Path(tmp) / "source.txt"
            source.write_text("training text", encoding="utf-8")

            self.assertEqual(sample_text([str(source)], 0), "")


if __name__ == "__main__":
    unittest.main()
