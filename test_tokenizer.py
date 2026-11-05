"""Focused standard-library regression tests for the dynamic byte-level BPE tokenizer."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tokenizer import DynamicTokenizer, NUM_SPECIAL


class DynamicTokenizerTests(unittest.TestCase):
    def test_byte_and_unicode_round_trip_before_and_after_growth(self) -> None:
        tokenizer = DynamicTokenizer(max_merges_per_expand=20)
        samples = ["", "hello, world!\n", "café 🌍", "  tabs\tand\nlines  ", "中文"]
        for sample in samples:
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

        old_ids = tokenizer.encode("hello hello")
        tokenizer.expand_vocab("hello hello hello café café", max_new_merges=20)
        self.assertEqual(tokenizer.decode(old_ids), "hello hello")
        for sample in samples:
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_special_tokens_and_invalid_ids(self) -> None:
        tokenizer = DynamicTokenizer()
        ids = tokenizer.encode("x", add_bos=True, add_eos=True)
        self.assertEqual(ids[0], tokenizer.bos_id)
        self.assertEqual(ids[-1], tokenizer.eos_id)
        self.assertEqual(tokenizer.decode(ids), "x")
        with self.assertRaises(ValueError):
            tokenizer.token_bytes(-1)
        with self.assertRaises(ValueError):
            tokenizer.decode([tokenizer.vocab_size])
        with self.assertRaises(TypeError):
            tokenizer.token_bytes(True)

    def test_zero_cache_does_not_retain_entries(self) -> None:
        tokenizer = DynamicTokenizer(cache_limit=0)
        tokenizer.encode("repeat")
        self.assertEqual(tokenizer._cache, {})

    def test_invalid_growth_limits_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DynamicTokenizer(max_merges_per_expand=-1)
        with self.assertRaises(ValueError):
            DynamicTokenizer(cache_limit=-1)
        tokenizer = DynamicTokenizer()
        with self.assertRaises(ValueError):
            tokenizer.expand_vocab("abc", max_new_merges=-1)

    def test_vocab_cap_is_respected(self) -> None:
        tokenizer = DynamicTokenizer(max_vocab_size=NUM_SPECIAL + 256 + 2)
        tokenizer.expand_vocab("alphabet alphabet alphabet", max_new_merges=100)
        self.assertLessEqual(tokenizer.vocab_size, tokenizer.max_vocab_size)

    def test_state_round_trip_and_atomic_file_load(self) -> None:
        tokenizer = DynamicTokenizer(max_merges_per_expand=32)
        tokenizer.expand_vocab("alpha alpha beta café café", max_new_merges=32)
        sample = "alpha café!"
        expected = tokenizer.encode(sample)
        clone = DynamicTokenizer.from_state(tokenizer.to_state())
        self.assertEqual(clone.encode(sample), expected)
        self.assertEqual(clone.decode(expected), sample)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"
            tokenizer.save_vocab(str(path))
            loaded = DynamicTokenizer()
            loaded.load_vocab(str(path))
            self.assertEqual(loaded.encode(sample), expected)

    def test_corrupt_state_is_rejected_without_mutating_live_tokenizer(self) -> None:
        tokenizer = DynamicTokenizer()
        tokenizer.expand_vocab("abc abc abc")
        before = tokenizer.to_state()
        malformed = copy.deepcopy(before)
        malformed["merges"][0][2] = 0
        with self.assertRaises(ValueError):
            tokenizer._restore(malformed)
        self.assertEqual(tokenizer.to_state(), before)

    def test_deterministic_merge_order(self) -> None:
        text = "abc abc abd abd"
        first = DynamicTokenizer(max_merges_per_expand=32)
        second = DynamicTokenizer(max_merges_per_expand=32)
        first.expand_vocab(text)
        second.expand_vocab(text)
        self.assertEqual(first.to_state(), second.to_state())


if __name__ == "__main__":
    unittest.main()
