"""Leakage-aware data splits and read-only graders for KAIN.

This module uses only the Python standard library and PyTorch. It does not
download data, train the model, update the tokenizer, or save checkpoints.
Split by complete documents before tokenizing/windowing; never put validation
or test examples into the training/replay path.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import string
import sys
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import chain
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

from network import IGNORE_INDEX
from tokenizer import BOS_ID, EOS_ID, PAD_ID


@dataclass(frozen=True)
class DatasetSplit:
    """Immutable document-level split, with exact duplicates removed first."""

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    seed: int
    duplicates_removed: int
    empty_documents_removed: int

    def assert_no_leakage(self) -> None:
        """Raise if normalized exact documents occur in more than one split."""
        seen: dict[str, str] = {}
        for split_name, documents in (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        ):
            for document in documents:
                fingerprint = _fingerprint(document)
                previous = seen.get(fingerprint)
                if previous is not None and previous != split_name:
                    raise ValueError(
                        f"exact document leakage between {previous} and {split_name}"
                    )
                seen[fingerprint] = split_name


def _normalized_document(text: str) -> str:
    return " ".join(text.casefold().split())


def _fingerprint(text: str) -> str:
    normalized = _normalized_document(text).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def split_documents(
    documents: Iterable[str],
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> DatasetSplit:
    """Deduplicate and deterministically split whole documents.

    Whitespace-only documents are dropped. Exact duplicate detection ignores
    case and repeated whitespace, but does not detect paraphrases or partial
    duplicates; related documents should be grouped before calling this.
    At least three unique, non-empty documents are required so every split has
    at least one document.
    """
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(not math.isfinite(value) or value <= 0.0 for value in fractions):
        raise ValueError("all split fractions must be finite and greater than zero")
    if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("train, validation, and test fractions must sum to 1")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")

    unique: list[str] = []
    seen: set[str] = set()
    duplicate_count = 0
    empty_count = 0
    for document in documents:
        if not isinstance(document, str):
            raise TypeError("every document must be a string")
        if not document.strip():
            empty_count += 1
            continue
        fingerprint = _fingerprint(document)
        if fingerprint in seen:
            duplicate_count += 1
            continue
        seen.add(fingerprint)
        unique.append(document)

    if len(unique) < 3:
        raise ValueError("at least three unique non-empty documents are required")

    exact_counts = [len(unique) * fraction for fraction in fractions]
    counts = [math.floor(value) for value in exact_counts]
    for index in sorted(range(3), key=lambda i: (-(exact_counts[i] - counts[i]), i))[:
        len(unique) - sum(counts)
    ]:
        counts[index] += 1
    # For very small corpora, largest-remainder allocation can leave a split
    # empty. Move documents from the largest split while preserving total size.
    for empty_index in (i for i, count in enumerate(counts) if count == 0):
        donors = [i for i, count in enumerate(counts) if count > 1]
        if not donors:
            raise ValueError("not enough unique documents for all three splits")
        donor = max(donors, key=lambda i: (counts[i], -i))
        counts[donor] -= 1
        counts[empty_index] = 1

    shuffled = list(unique)
    random.Random(seed).shuffle(shuffled)
    train_end = counts[0]
    validation_end = train_end + counts[1]
    result = DatasetSplit(
        train=tuple(shuffled[:train_end]),
        validation=tuple(shuffled[train_end:validation_end]),
        test=tuple(shuffled[validation_end:]),
        seed=seed,
        duplicates_removed=duplicate_count,
        empty_documents_removed=empty_count,
    )
    result.assert_no_leakage()
    return result


@dataclass(frozen=True)
class LanguageModelScore:
    """Token-weighted next-token score for a fixed document set."""

    mean_nll: float
    perplexity: float
    token_count: int
    document_count: int
    metabolic_cost: float | None = None


def perplexity(mean_nll: float) -> float:
    """Return exp(mean NLL), or infinity if the result exceeds float range."""
    value = float(mean_nll)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("mean NLL must be finite and non-negative")
    if value > math.log(sys.float_info.max):
        return math.inf
    return math.exp(value)


def evaluate_language_model(
    brain: Any,
    documents: Iterable[str | Sequence[int]],
    batch_size: int | None = None,
) -> LanguageModelScore:
    """Measure next-token NLL without training, tokenizer growth, or saving.

    Each document gets its own BOS/EOS boundaries. Targets are visited exactly
    once with non-overlapping target blocks, and the reported mean is weighted
    by target-token count rather than by batch count.
    """
    document_iterator = iter(documents)
    try:
        first_document = next(document_iterator)
    except StopIteration as exc:
        raise ValueError("evaluation requires at least one document") from exc
    def document_tokens(document: str | Sequence[int]) -> list[int]:
        if isinstance(document, str):
            return [BOS_ID, *tokenizer.encode(document), EOS_ID]
        if isinstance(document, (list, tuple)) or (hasattr(document, "dtype") and hasattr(document, "shape")):
            tokens = [int(token) for token in document]
            if any(token < 0 or token >= model.vocab_size for token in tokens):
                raise ValueError("evaluation token id is outside the model vocabulary")
            return tokens
        raise TypeError("each evaluation document must be text or a one-dimensional token sequence")

    if batch_size is None:
        batch_size = int(getattr(getattr(brain, "train_config", None), "batch_size", 8))
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    model = brain.model
    tokenizer = brain.tokenizer
    document_tokens(first_document)
    device = torch.device(brain.device)
    block_size = int(model.config.block_size)
    if block_size < 1:
        raise ValueError("model block_size must be positive")
    if tokenizer.vocab_size != model.vocab_size:
        raise ValueError("tokenizer and model vocabularies are out of sync")

    lock = getattr(brain, "_lock", None)
    context = lock if lock is not None else nullcontext()
    total_loss = 0.0
    total_tokens = 0
    evaluated_documents = 0
    metabolic_costs: list[float] = []

    with context:
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                window_inputs: list[list[int]] = []
                window_targets: list[list[int]] = []

                def score_batch() -> None:
                    nonlocal total_loss, total_tokens, window_inputs, window_targets
                    if not window_inputs:
                        return
                    width = max(map(len, window_inputs))
                    inputs = torch.full(
                        (len(window_inputs), width), PAD_ID, dtype=torch.long, device=device
                    )
                    targets = torch.full(
                        (len(window_targets), width), IGNORE_INDEX,
                        dtype=torch.long, device=device,
                    )
                    for row, (input_ids, target_ids) in enumerate(zip(window_inputs, window_targets)):
                        inputs[row, :len(input_ids)] = torch.tensor(input_ids, dtype=torch.long, device=device)
                        targets[row, :len(target_ids)] = torch.tensor(target_ids, dtype=torch.long, device=device)

                    logits, _ = model(inputs)
                    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
                        raise ValueError("model logits must have shape (batch, time, vocabulary)")
                    valid = targets != IGNORE_INDEX
                    token_count = int(valid.sum().item())
                    if token_count == 0:
                        window_inputs, window_targets = [], []
                        return
                    loss_sum = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        targets.reshape(-1),
                        ignore_index=IGNORE_INDEX,
                        reduction="sum",
                    )
                    value = float(loss_sum.item())
                    if not math.isfinite(value):
                        raise ValueError("model produced non-finite evaluation loss")
                    total_loss += value
                    total_tokens += token_count
                    cost = getattr(model, "last_metabolic_cost", None)
                    if torch.is_tensor(cost):
                        cost_value = float(cost.item())
                        if math.isfinite(cost_value):
                            metabolic_costs.append(cost_value)
                    window_inputs, window_targets = [], []

                for document in chain((first_document,), document_iterator):
                    token_ids = document_tokens(document)
                    if len(token_ids) < 2:
                        continue
                    evaluated_documents += 1
                    # A target position is consumed once; the previous token is
                    # supplied as context, and document boundaries never mix.
                    for target_start in range(1, len(token_ids), block_size):
                        target_end = min(target_start + block_size, len(token_ids))
                        window_inputs.append(token_ids[target_start - 1:target_end - 1])
                        window_targets.append(token_ids[target_start:target_end])
                        if len(window_inputs) >= batch_size:
                            score_batch()
                score_batch()
        finally:
            if was_training:
                model.train()

    if total_tokens == 0:
        raise ValueError("evaluation documents produced no target tokens")
    mean_nll = total_loss / total_tokens
    return LanguageModelScore(
        mean_nll=mean_nll,
        perplexity=perplexity(mean_nll),
        token_count=total_tokens,
        document_count=evaluated_documents,
        metabolic_cost=(sum(metabolic_costs) / len(metabolic_costs) if metabolic_costs else None),
    )


def _normalize_answer(answer: str) -> str:
    lowered = answer.casefold()
    without_punctuation = "".join(" " if char in string.punctuation else char for char in lowered)
    tokens = without_punctuation.split()
    # Match the conventional English QA normalization used by SQuAD-style
    # exact match/F1: articles and punctuation do not determine correctness.
    return " ".join(token for token in tokens if token not in {"a", "an", "the"})


def score_answers(predictions: Sequence[str], references: Sequence[str]) -> dict[str, float | int]:
    """Compute macro exact match and token-multiset F1 for paired answers."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not predictions:
        raise ValueError("at least one prediction/reference pair is required")
    if any(not isinstance(value, str) for value in (*predictions, *references)):
        raise TypeError("predictions and references must contain only strings")

    exact = 0
    f1_total = 0.0
    for prediction, reference in zip(predictions, references):
        pred = _normalize_answer(prediction)
        ref = _normalize_answer(reference)
        exact += int(pred == ref)
        pred_tokens = Counter(pred.split())
        ref_tokens = Counter(ref.split())
        overlap = sum((pred_tokens & ref_tokens).values())
        if not pred_tokens and not ref_tokens:
            f1 = 1.0
        elif overlap == 0:
            f1 = 0.0
        else:
            precision = overlap / sum(pred_tokens.values())
            recall = overlap / sum(ref_tokens.values())
            f1 = 2.0 * precision * recall / (precision + recall)
        f1_total += f1
    count = len(predictions)
    return {"count": count, "exact_match": exact / count, "f1": f1_total / count}


def classification_accuracy(predictions: Sequence[Any], references: Sequence[Any]) -> float:
    """Return accuracy for aligned intent labels or other categorical outputs."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not predictions:
        raise ValueError("at least one prediction/reference pair is required")
    return sum(prediction == reference for prediction, reference in zip(predictions, references)) / len(predictions)
