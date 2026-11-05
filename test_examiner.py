"""Regression tests for leakage-aware dataset splitting and held-out grading."""

from __future__ import annotations

import math
import threading
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from examiner import (
    classification_accuracy,
    evaluate_language_model,
    perplexity,
    score_answers,
    split_documents,
)
from tokenizer import DynamicTokenizer


class UniformModel(nn.Module):
    def __init__(self, vocab_size: int, block_size: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(block_size=block_size)
        self.vocab_size = vocab_size
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, input_ids):
        batch, time = input_ids.shape
        logits = self.anchor + torch.zeros(
            batch, time, self.vocab_size, device=input_ids.device
        )
        return logits, None


class FakeBrain:
    def __init__(self, block_size: int = 3) -> None:
        self.tokenizer = DynamicTokenizer(learn_merges=False, add_new_chars=False)
        self.model = UniformModel(self.tokenizer.vocab_size, block_size)
        self.device = "cpu"
        self.train_config = SimpleNamespace(batch_size=2)
        self._lock = threading.RLock()


class DatasetSplitTests(unittest.TestCase):
    def test_split_is_seeded_document_level_and_deduplicates(self) -> None:
        docs = ["Doc A", "Doc B", "Doc C", "Doc D", "Doc E", "DOC A", "  "]
        first = split_documents(docs, seed=19)
        second = split_documents(docs, seed=19)
        self.assertEqual(first, second)
        self.assertEqual((len(first.train), len(first.validation), len(first.test)), (3, 1, 1))
        self.assertEqual(first.duplicates_removed, 1)
        self.assertEqual(first.empty_documents_removed, 1)
        first.assert_no_leakage()

    def test_tiny_corpus_still_populates_every_split(self) -> None:
        split = split_documents(["one", "two", "three"], 0.8, 0.1, 0.1)
        self.assertEqual((len(split.train), len(split.validation), len(split.test)), (1, 1, 1))

    def test_invalid_split_inputs_fail_clearly(self) -> None:
        with self.assertRaises(ValueError):
            split_documents(["one", "two", "three"], 0.8, 0.2, 0.2)
        with self.assertRaises(ValueError):
            split_documents(["same", "SAME", " same  "])
        with self.assertRaises(TypeError):
            split_documents(["one", "two", 3])


class GraderTests(unittest.TestCase):
    def test_language_model_score_counts_each_target_once_and_restores_mode(self) -> None:
        brain = FakeBrain(block_size=3)
        brain.model.train()
        docs = ["a", "longer text", ""]
        expected_tokens = sum(len(brain.tokenizer.encode(doc)) + 1 for doc in docs)
        before_vocab = brain.tokenizer.vocab_size
        score = evaluate_language_model(brain, docs, batch_size=2)
        self.assertEqual(score.token_count, expected_tokens)
        self.assertEqual(score.document_count, len(docs))
        self.assertAlmostEqual(score.mean_nll, math.log(brain.tokenizer.vocab_size), places=5)
        self.assertAlmostEqual(score.perplexity, brain.tokenizer.vocab_size, places=3)
        self.assertTrue(brain.model.training)
        self.assertEqual(brain.tokenizer.vocab_size, before_vocab)
        self.assertIsNone(brain.model.anchor.grad)

    def test_language_model_score_is_independent_of_batch_size(self) -> None:
        brain = FakeBrain(block_size=4)
        docs = ["first", "second document", "third is longer than one block"]
        single = evaluate_language_model(brain, docs, batch_size=1)
        batched = evaluate_language_model(brain, docs, batch_size=8)
        self.assertEqual(single.token_count, batched.token_count)
        self.assertAlmostEqual(single.mean_nll, batched.mean_nll, places=5)

    def test_language_model_rejects_invalid_input(self) -> None:
        brain = FakeBrain()
        with self.assertRaises(ValueError):
            evaluate_language_model(brain, [])
        with self.assertRaises(TypeError):
            evaluate_language_model(brain, ["valid", 42])
        with self.assertRaises(ValueError):
            evaluate_language_model(brain, ["text"], batch_size=0)

    def test_answer_and_classification_metrics(self) -> None:
        answers = score_answers(["The Blue sky!", "red green"], ["blue sky", "green"])
        self.assertEqual(answers["count"], 2)
        self.assertEqual(answers["exact_match"], 0.5)
        self.assertAlmostEqual(answers["f1"], 5 / 6)
        self.assertEqual(classification_accuracy(["open", "close", "open"], ["open", "open", "open"]), 2 / 3)
        with self.assertRaises(ValueError):
            score_answers(["yes"], [])
        with self.assertRaises(ValueError):
            classification_accuracy([], [])

    def test_perplexity_rejects_invalid_nll_and_handles_overflow(self) -> None:
        self.assertAlmostEqual(perplexity(math.log(4.0)), 4.0)
        with self.assertRaises(ValueError):
            perplexity(-0.1)
        with self.assertRaises(ValueError):
            perplexity(float("nan"))
        self.assertTrue(math.isinf(perplexity(1000.0)))


if __name__ == "__main__":
    unittest.main()
