"""``AutonomousBrain``: the public face of the cognitive engine.

External code (e.g. a headless-browser "eye") only needs:

    brain.feed_text(text, epochs=1, domain="...")
    brain.generate(prompt, ...)
    brain.save_checkpoint(path) / brain.load_checkpoint(path)

or it can push text into an ``IntakeBuffer`` and let ``consume_intake`` pull it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import numpy as np

from examiner import evaluate_language_model
from memory import (
    IntakeBuffer,
    LossEngine,
    RehearsalSampler,
    ReplayBuffer,
    TrainConfig,
    chunk_tokens,
    collate_windows,
)
from network import IGNORE_INDEX, BrainConfig, BrainNetwork
from streaming import Segment, expand_paths, iter_file_segments, iter_text_segments, sample_text, shuffled
from tokenizer import BOS_ID, EOS_ID, PAD_ID, DynamicTokenizer

logger = logging.getLogger("brain")

CHECKPOINT_VERSION = 5


@dataclass
class StepMetrics:
    """One logged optimisation step."""

    step: int
    loss: float
    perplexity: float
    lr: float
    grad_norm: float
    n_fresh: int
    n_replay: int
    domain: str
    vocab_size: int
    skipped: bool
    metabolic_cost: Optional[float] = None


@dataclass
class FeedReport:
    """Summary of one ``feed_text`` call."""

    domain: str
    tokens: int = 0
    steps: int = 0
    skipped_steps: int = 0
    vocab_added: int = 0
    losses: List[float] = field(default_factory=list)
    tokens_trained: int = 0   # tokens pushed through the network (fresh + replay)
    seconds: float = 0.0
    metabolic_cost_total: float = 0.0
    metabolic_cost_steps: int = 0

    @property
    def tokens_per_sec(self) -> float:
        return self.tokens_trained / self.seconds if self.seconds > 0 else 0.0

    def merge(self, other: "FeedReport") -> None:
        self.tokens += other.tokens
        self.steps += other.steps
        self.skipped_steps += other.skipped_steps
        self.vocab_added += other.vocab_added
        self.losses.extend(other.losses)
        self.tokens_trained += other.tokens_trained
        self.seconds += other.seconds
        self.metabolic_cost_total += other.metabolic_cost_total
        self.metabolic_cost_steps += other.metabolic_cost_steps

    @property
    def mean_metabolic_cost(self) -> Optional[float]:
        return (self.metabolic_cost_total / self.metabolic_cost_steps
                if self.metabolic_cost_steps else None)

    @property
    def first_loss(self) -> float:
        return self.losses[0] if self.losses else float("nan")

    @property
    def last_loss(self) -> float:
        return self.losses[-1] if self.losses else float("nan")

    @property
    def mean_loss(self) -> float:
        return sum(self.losses) / len(self.losses) if self.losses else float("nan")

    def head_mean(self, k: int = 5) -> float:
        part = self.losses[:k]
        return sum(part) / len(part) if part else float("nan")

    def tail_mean(self, k: int = 5) -> float:
        part = self.losses[-k:]
        return sum(part) / len(part) if part else float("nan")


class AutonomousBrain:
    """Network + dynamic tokenizer + rehearsal memory behind three clean methods."""

    def __init__(
        self,
        model_config: Optional[BrainConfig] = None,
        train_config: Optional[TrainConfig] = None,
        tokenizer: Optional[DynamicTokenizer] = None,
        device: Optional[str] = None,
        seed: Optional[int] = 1337,
    ) -> None:
        self._lock = threading.RLock()
        if device:
            self.device = torch.device(device)
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            self.device = torch.device("xpu")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.train_config = train_config if train_config is not None else TrainConfig()
        self.train_config.validate()
        self.tokenizer = tokenizer if tokenizer is not None else DynamicTokenizer()
        self._seed = 0 if seed is None else int(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self._shuffle_gen = torch.Generator()
        self._shuffle_gen.manual_seed(self._seed)

        base_cfg = model_config if model_config is not None else BrainConfig()
        cfg = dataclasses.replace(base_cfg, vocab_size=self.tokenizer.vocab_size)
        self.model = BrainNetwork(cfg).to(self.device)
        self.engine = LossEngine(self.model, self.train_config, self.device)
        self.replay = ReplayBuffer(self.train_config.replay_capacity, seed=self._seed)
        self.sampler = self._make_sampler()
        self._replay_sources: Deque[Tuple[str, str, bool, bool]] = deque()
        self._replay_source_chars = 0
        self._replay_source_limit = min(
            4_000_000,
            max(262_144, self.train_config.replay_capacity * self.model.config.block_size * 4),
        )
        self.history: Deque[StepMetrics] = deque(maxlen=self.train_config.history_limit)
        self.tokens_seen = 0
        self._data_cursor: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _make_sampler(self) -> RehearsalSampler:
        tc = self.train_config
        return RehearsalSampler(self.replay, tc.batch_size, tc.replay_fraction, tc.balance_domains)

    def _stride(self) -> int:
        stride = self.train_config.stride
        return stride if stride is not None else max(1, self.model.config.block_size // 2)

    def _sync_vocab(self) -> int:
        """Grow the network (and optimizer state) to match the tokenizer."""
        old_size = self.model.vocab_size
        new_size = self.tokenizer.vocab_size
        if new_size > old_size:
            self.model.resize_token_embeddings(new_size, self.tokenizer.parents_since(old_size))
            self.engine.on_parameters_resized()
            logger.info("vocabulary grew %d -> %d; embeddings resized", old_size, new_size)
        elif new_size < old_size:
            raise RuntimeError("tokenizer vocabulary is smaller than the network's; state is inconsistent")
        return new_size - old_size

    def _rebuild_replay_windows(self) -> None:
        """Re-tokenize retained lesson text after BPE merges change old encodings."""
        rebuilt = ReplayBuffer(self.train_config.replay_capacity, seed=self._seed)
        for text, domain, add_bos, add_eos in self._replay_sources:
            ids = self.tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
            windows = chunk_tokens(ids, self.model.config.block_size, self._stride())
            rebuilt.add_many(windows, domain)
        self.replay = rebuilt
        self.sampler = self._make_sampler()

    def _remember_replay_source(self, text: str, domain: str, add_bos: bool, add_eos: bool) -> None:
        """Keep bounded, domain-balanced source text for tokenizer-aligned replay."""
        domains = {source_domain for _, source_domain, _, _ in self._replay_sources}
        domains.add(domain)
        per_domain_limit = max(1, self._replay_source_limit // len(domains))

        def trim_domain(source_domain: str) -> None:
            count = sum(len(source_text) for source_text, name, _, _ in self._replay_sources
                        if name == source_domain)
            while count > per_domain_limit:
                index = next((i for i, (_, name, _, _) in enumerate(self._replay_sources)
                              if name == source_domain), None)
                if index is None:
                    break
                old_text, old_domain, old_bos, old_eos = self._replay_sources[index]
                excess = count - per_domain_limit
                if len(old_text) <= excess:
                    del self._replay_sources[index]
                    count -= len(old_text)
                else:
                    self._replay_sources[index] = (old_text[excess:], old_domain, False, old_eos)
                    count -= excess

        # When a new subject appears, free an equal share for it instead of letting
        # the first, longest-running subject monopolise the bounded archive.
        for source_domain in domains:
            trim_domain(source_domain)
        if len(text) > per_domain_limit:
            text = text[-per_domain_limit:]
            add_bos = False
        self._replay_sources.append((text, domain, add_bos, add_eos))
        trim_domain(domain)
        self._replay_source_chars = sum(len(source_text) for source_text, _, _, _ in self._replay_sources)

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def feed_text(
        self,
        text: str,
        epochs: int = 1,
        domain: str = "default",
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> FeedReport:
        """Learn from raw text.

        Pipeline: expand vocabulary -> tokenize -> window -> for each update mix
        fresh windows with rehearsal samples -> cross-entropy -> AdamW update.
        The fed windows are added to the replay buffer *after* training on them,
        so the rehearsal share of every batch is genuinely historical data.
        For text larger than a few MB use ``feed_files`` / ``feed_stream``.
        """
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if not text or not text.strip():
            return FeedReport(domain=domain)
        with self._lock:
            return self._ingest(text, epochs, domain, add_bos, add_eos)

    def feed_token_ids(self, token_ids: Sequence[int], epochs: int = 1,
                       domain: str = "token-memmap") -> FeedReport:
        """Train directly from an already tokenized bounded slice."""
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        ids = [int(value) for value in token_ids]
        if any(value < 0 or value >= self.model.vocab_size for value in ids):
            raise ValueError("pre-tokenized input contains an id outside the model vocabulary")
        report = FeedReport(domain=domain, tokens=len(ids))
        if not ids:
            return report
        with self._lock:
            started = time.perf_counter()
            windows = chunk_tokens(ids, self.model.config.block_size, self._stride())
            if not windows:
                return report
            tc = self.train_config
            fresh_per_batch = self.sampler.new_per_batch()
            pending: List[Tuple[torch.Tensor, torch.Tensor]] = []
            pending_fresh = pending_replay = 0
            finished = False
            for _ in range(epochs):
                order = torch.randperm(len(windows), generator=self._shuffle_gen).tolist()
                for start in range(0, len(order), fresh_per_batch):
                    fresh = [windows[i] for i in order[start:start + fresh_per_batch]]
                    batch, n_fresh, n_replay = self.sampler.mix(fresh)
                    inputs, targets = collate_windows(batch, PAD_ID)
                    pending.append((inputs.to(self.device), targets.to(self.device)))
                    pending_fresh += n_fresh
                    pending_replay += n_replay
                    if len(pending) >= tc.grad_accum_steps:
                        self._optimizer_step(pending, pending_fresh, pending_replay, domain, report)
                        pending, pending_fresh, pending_replay = [], 0, 0
                        if tc.max_steps_per_feed is not None and report.steps >= tc.max_steps_per_feed:
                            finished = True
                            break
                if finished:
                    break
            if pending and not finished:
                self._optimizer_step(pending, pending_fresh, pending_replay, domain, report)
            self.replay.add_many(windows, domain)
            self.tokens_seen += report.tokens * max(1, epochs)
            report.seconds = time.perf_counter() - started
        return report

    def feed_token_memmap(self, path: str, chunk_tokens: int = 65_536,
                          domain: str = "token-memmap", shuffle_seed: Optional[int] = None,
                          epochs: int = 1,
                          checkpoint_path: Optional[str] = None) -> FeedReport:
        """Stream a uint16 NumPy token memmap and save the next token position."""
        if chunk_tokens < 1 or epochs < 1:
            raise ValueError("chunk_tokens and epochs must be >= 1")
        mapped_path = os.path.realpath(path)
        stat = os.stat(mapped_path)
        content_hash = hashlib.sha256()
        with open(mapped_path, "rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                content_hash.update(block)
        signature = hashlib.sha256(f"{os.path.basename(mapped_path)}:{stat.st_size}:{content_hash.hexdigest()}".encode("utf-8")).hexdigest()
        data = np.memmap(mapped_path, dtype=np.uint16, mode="r")
        total = FeedReport(domain=domain)
        cursor = self._data_cursor
        start = 0
        domain_key = domain
        if cursor and not cursor.get("pass_complete"):
            if (cursor.get("kind") != "token_memmap" or cursor.get("source_signature") != signature
                    or cursor.get("shuffle_seed") != shuffle_seed
                    or cursor.get("chunk_tokens") != chunk_tokens
                    or cursor.get("epochs") != epochs
                    or cursor.get("domain") != domain_key):
                raise ValueError("cannot resume token memmap cursor: source, seed, or chunk size changed")
            start = int(cursor["next_token"])
        elif cursor:
            self._data_cursor = None
        for offset in range(start, len(data), chunk_tokens):
            end = min(len(data), offset + chunk_tokens)
            report = self.feed_token_ids(data[offset:end], epochs=epochs, domain=domain)
            total.merge(report)
            self._data_cursor = {
                "kind": "token_memmap", "source_signature": signature,
                "shuffle_seed": shuffle_seed, "chunk_tokens": chunk_tokens, "epochs": epochs,
                "domain": domain_key,
                "next_token": end, "pass_complete": False,
            }
            if checkpoint_path:
                self.save_checkpoint(checkpoint_path)
        self._data_cursor = {
            "kind": "token_memmap", "source_signature": signature,
            "shuffle_seed": shuffle_seed, "chunk_tokens": chunk_tokens, "epochs": epochs,
            "domain": domain_key,
            "pass_complete": True,
            "next_seed": shuffle_seed + 1 if shuffle_seed is not None else None,
        }
        if checkpoint_path:
            self.save_checkpoint(checkpoint_path)
        del data
        return total

    def _ingest(self, text: str, epochs: int, domain: str, add_bos: bool, add_eos: bool) -> FeedReport:
        started = time.perf_counter()
        tc = self.train_config
        report = FeedReport(domain=domain)
        report.vocab_added = self.tokenizer.expand_vocab(text)
        self._sync_vocab()
        if report.vocab_added:
            self._rebuild_replay_windows()

        ids = self.tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
        report.tokens = len(ids)
        windows = chunk_tokens(ids, self.model.config.block_size, self._stride())
        if not windows:
            return report

        fresh_per_batch = self.sampler.new_per_batch()
        pending: List[Tuple[torch.Tensor, torch.Tensor]] = []
        pending_fresh = 0
        pending_replay = 0
        finished = False

        for _ in range(epochs):
            order = torch.randperm(len(windows), generator=self._shuffle_gen).tolist()
            for start in range(0, len(order), fresh_per_batch):
                fresh = [windows[i] for i in order[start:start + fresh_per_batch]]
                batch, n_fresh, n_replay = self.sampler.mix(fresh)
                inputs, targets = collate_windows(batch, PAD_ID)
                pending.append((inputs.to(self.device), targets.to(self.device)))
                pending_fresh += n_fresh
                pending_replay += n_replay
                if len(pending) >= tc.grad_accum_steps:
                    self._optimizer_step(pending, pending_fresh, pending_replay, domain, report)
                    pending, pending_fresh, pending_replay = [], 0, 0
                    if tc.max_steps_per_feed is not None and report.steps >= tc.max_steps_per_feed:
                        finished = True
                        break
            if finished:
                break
        if pending and not finished:
            self._optimizer_step(pending, pending_fresh, pending_replay, domain, report)

        self.replay.add_many(windows, domain)
        self._remember_replay_source(text, domain, add_bos, add_eos)
        self.tokens_seen += report.tokens * max(1, epochs)
        report.seconds = time.perf_counter() - started
        return report

    def _optimizer_step(
        self,
        micro_batches: List[Tuple[torch.Tensor, torch.Tensor]],
        n_fresh: int,
        n_replay: int,
        domain: str,
        report: FeedReport,
    ) -> None:
        tc = self.train_config
        result = self.engine.train_step(micro_batches)
        step = self.engine.scheduler.global_step
        perplexity = math.exp(min(result.loss, 20.0)) if math.isfinite(result.loss) else float("nan")
        self.history.append(
            StepMetrics(
                step=step,
                loss=result.loss,
                perplexity=perplexity,
                lr=result.lr,
                grad_norm=result.grad_norm,
                n_fresh=n_fresh,
                n_replay=n_replay,
                domain=domain,
                vocab_size=self.model.vocab_size,
                skipped=result.skipped,
                metabolic_cost=result.metabolic_cost,
            )
        )
        report.tokens_trained += sum(int(x.numel()) for x, _ in micro_batches)
        if result.metabolic_cost is not None and math.isfinite(result.metabolic_cost):
            report.metabolic_cost_total += result.metabolic_cost
            report.metabolic_cost_steps += 1
        if result.skipped:
            report.skipped_steps += 1
            logger.warning("update skipped: non-finite loss or gradient")
            return
        report.steps += 1
        report.losses.append(result.loss)
        if tc.log_every > 0 and step % tc.log_every == 0:
            logger.info(
                "step %6d | loss %.4f | ppl %9.2f | lr %.2e | gnorm %.2f | fresh %d replay %d | %s",
                step, result.loss, perplexity, result.lr, result.grad_norm, n_fresh, n_replay, domain,
            )
        if result.restarted:
            logger.info("step %6d | learning-rate schedule restarted", step)

    # ------------------------------------------------------------------ #
    # Large-scale ingestion
    # ------------------------------------------------------------------ #
    def bootstrap_tokenizer(self, texts: Iterable[str], target_vocab_size: int = 32000, sample_chars: int = 20_000_000) -> int:
        """Pre-learn a full-size vocabulary from a representative sample.

        Do this once, *before* large-scale training, so that frequent subwords
        exist (and get trained) from the first step instead of appearing
        gradually.  The network's embedding table is resized to match.
        """
        parts: List[str] = []
        total = 0
        for text in texts:
            parts.append(text)
            total += len(text)
            if total >= sample_chars:
                break
        with self._lock:
            budget = max(0, min(target_vocab_size, self.tokenizer.max_vocab_size) - self.tokenizer.vocab_size)
            added = self.tokenizer.expand_vocab("\n".join(parts), max_new_merges=budget)
            self._sync_vocab()
            if added:
                self._rebuild_replay_windows()
            logger.info("tokenizer bootstrap: +%d tokens (vocab %d)", added, self.tokenizer.vocab_size)
            return added

    def _feed_segments(
        self,
        segments: Iterable[Segment],
        domain: str,
        epochs: int,
        checkpoint_path: Optional[str],
        checkpoint_every: int,
        label: str,
    ) -> FeedReport:
        total = FeedReport(domain=domain)
        for count, (segment, first, last) in enumerate(segments, start=1):
            with self._lock:
                part = self._ingest(segment, epochs, domain, add_bos=first, add_eos=last)
            total.merge(part)
            logger.info(
                "%s | segment %d | %.0f tok/s | loss %.4f | vocab %d",
                label, count, part.tokens_per_sec, part.tail_mean(), self.model.vocab_size,
            )
            if checkpoint_path and checkpoint_every > 0 and count % checkpoint_every == 0:
                self.save_checkpoint(checkpoint_path)
        return total

    def feed_stream(
        self,
        documents: Iterable[str],
        domain: str = "default",
        epochs: int = 1,
        chunk_chars: int = 1_000_000,
        checkpoint_path: Optional[str] = None,
        checkpoint_every: int = 10,
    ) -> FeedReport:
        """Learn from any iterable of documents (a crawler queue, a database cursor, ...)."""
        def segments() -> Iterator[Segment]:
            for document in documents:
                yield from iter_text_segments(document, chunk_chars)
        return self._feed_segments(segments(), domain, epochs, checkpoint_path, checkpoint_every, "stream")

    def feed_files(
        self,
        sources: Sequence[str],
        domain: Union[str, Callable[[str], str]] = "corpus",
        epochs: int = 1,
        chunk_chars: int = 1_000_000,
        shuffle_seed: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
        checkpoint_every: int = 10,
    ) -> FeedReport:
        """Stream text files / directories of arbitrary size through the brain.

        Files are read ``chunk_chars`` at a time (never fully in RAM).  ``domain``
        may be a callable ``path -> domain`` so replay can balance across sources.
        """
        paths = expand_paths(sources)
        source_signature = self._file_source_signature(paths)
        if shuffle_seed is not None:
            paths = shuffled(paths, shuffle_seed)
        total = FeedReport(domain=domain if isinstance(domain, str) else "mixed")
        cursor = self._data_cursor
        start_file = 0
        start_segment = 0
        domain_key = (domain if isinstance(domain, str) else
                      f"{getattr(domain, '__module__', '')}.{getattr(domain, '__qualname__', type(domain).__qualname__)}")
        if cursor:
            if cursor.get("pass_complete"):
                self._data_cursor = None
            else:
                if cursor.get("kind", "file") != "file":
                    raise ValueError("cannot resume file feed: checkpoint contains a different input type")
                expected = (source_signature, shuffle_seed, int(chunk_chars), int(epochs), domain_key)
                actual = (cursor.get("source_signature"), cursor.get("shuffle_seed"),
                          cursor.get("chunk_chars"), cursor.get("epochs"), cursor.get("domain"))
                if actual != expected:
                    raise ValueError("cannot resume data cursor: sources, shuffle seed, chunk size, or epochs changed")
                start_file = int(cursor["file_index"])
                start_segment = int(cursor["next_segment"])

        for file_index, path in enumerate(paths):
            if file_index < start_file:
                continue
            name = domain(path) if callable(domain) else domain
            part = FeedReport(domain=name)
            first_segment = start_segment if file_index == start_file else 0
            for segment_index, (segment, first, last) in enumerate(iter_file_segments(path, chunk_chars)):
                if segment_index < first_segment:
                    continue
                with self._lock:
                    item_report = self._ingest(segment, epochs, name, first, last)
                part.merge(item_report)
                self._data_cursor = {
                    "kind": "file", "source_signature": source_signature, "shuffle_seed": shuffle_seed, "domain": domain_key,
                    "chunk_chars": int(chunk_chars), "epochs": int(epochs),
                    "file_index": file_index, "next_segment": segment_index + 1,
                    "pass_complete": False,
                }
                logger.info("%s | segment %d | %.0f tok/s | loss %.4f | vocab %d",
                            os.path.basename(path), segment_index + 1, item_report.tokens_per_sec,
                            item_report.tail_mean(), self.model.vocab_size)
                if checkpoint_path and checkpoint_every > 0 and (segment_index + 1) % checkpoint_every == 0:
                    self.save_checkpoint(checkpoint_path)
            total.merge(part)
            self._data_cursor = {
                "kind": "file", "source_signature": source_signature, "shuffle_seed": shuffle_seed, "domain": domain_key,
                "chunk_chars": int(chunk_chars), "epochs": int(epochs),
                "file_index": file_index + 1, "next_segment": 0,
                "pass_complete": False,
            }
            if checkpoint_path:
                self.save_checkpoint(checkpoint_path)
            start_segment = 0
        self._data_cursor = {
            "kind": "file", "source_signature": source_signature, "shuffle_seed": shuffle_seed, "domain": domain_key,
            "chunk_chars": int(chunk_chars), "epochs": int(epochs),
            "pass_complete": True,
            "next_seed": shuffle_seed + 1 if shuffle_seed is not None else None,
        }
        if checkpoint_path:
            self.save_checkpoint(checkpoint_path)
        return total

    @staticmethod
    def _file_source_signature(paths: Sequence[str]) -> str:
        records = []
        for path in paths:
            stat = os.stat(path)
            digest = hashlib.sha256()
            with open(path, "rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
            records.append((os.path.basename(path), stat.st_size, digest.hexdigest()))
        records.sort()
        return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode("utf-8")).hexdigest()

    def consume_intake(self, intake: IntakeBuffer, max_items: Optional[int] = None, epochs: int = 1) -> List[FeedReport]:
        """Drain an ``IntakeBuffer`` and learn from every queued item in order."""
        reports: List[FeedReport] = []
        for item in intake.drain(max_items):
            reports.append(self.feed_text(item.text, epochs=epochs, domain=item.domain))
        return reports

    def notify_distribution_shift(self) -> None:
        """Hint that the data source changed; restarts the LR cycle immediately."""
        with self._lock:
            self.engine.scheduler.restart()

    @torch.no_grad()
    def evaluate_metrics(self, text: str) -> Dict[str, Optional[float]]:
        """Return held-out loss and optional novelty friction without model updates."""
        score = evaluate_language_model(self, [text])
        return {"loss": score.mean_nll, "metabolic_cost": score.metabolic_cost}

    def evaluate_loss(self, text: str) -> float:
        """Backward-compatible loss-only view of :meth:`evaluate_metrics`."""
        return self.evaluate_metrics(text)["loss"]

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 40,
        stop_at_eos: bool = True,
        include_prompt: bool = False,
    ) -> str:
        """Autoregressively continue ``prompt`` using the current weights.

        ``temperature <= 0`` selects greedy decoding.  Returns only the newly
        generated continuation unless ``include_prompt`` is True.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        with self._lock:
            prompt_ids = [BOS_ID] + self.tokenizer.encode(prompt)
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            out = self.model.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_id=EOS_ID if stop_at_eos else None,
                suppress_ids=(PAD_ID, BOS_ID),
            )
            continuation = self.tokenizer.decode(out[0, len(prompt_ids):].tolist())
            return prompt + continuation if include_prompt else continuation

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def loss_history(self) -> List[float]:
        return [m.loss for m in self.history if not m.skipped]

    @property
    def global_step(self) -> int:
        return self.engine.scheduler.global_step

    def enable_ontic_monads(self) -> None:
        """Enable optional novelty memories without resetting the current weights or optimizer."""
        with self._lock:
            self.model.enable_ontic_monads()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, path: str) -> None:
        """Persist weights, optimizer + scheduler, tokenizer, replay memory and metrics."""
        with self._lock:
            payload: Dict[str, Any] = {
                "format_version": CHECKPOINT_VERSION,
                "model_config": self.model.config.to_dict(),
                "train_config": self.train_config.to_dict(),
                "model": self.model.state_dict(),
                "engine": self.engine.state_dict(),
                "tokenizer": self.tokenizer.to_state(),
                "replay": self.replay.state_dict(),
                "replay_sources": [
                    {"text": text, "domain": domain, "add_bos": add_bos, "add_eos": add_eos}
                    for text, domain, add_bos, add_eos in self._replay_sources
                ],
                "history": [asdict(m) for m in self.history],
                "tokens_seen": self.tokens_seen,
                "seed": self._seed,
                "rng_state": self._capture_rng_state(),
                "data_cursor": self._data_cursor,
            }
            directory = os.path.dirname(os.path.abspath(path))
            os.makedirs(directory, exist_ok=True)
            tmp_path = f"{path}.tmp"
            torch.save(payload, tmp_path)
            os.replace(tmp_path, path)
            logger.info("checkpoint saved to %s (step %d)", path, self.global_step)

    def load_checkpoint(self, path: str) -> None:
        """Restore everything written by ``save_checkpoint`` (in place)."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        checkpoint_version = int(payload.get("format_version", 0))
        if checkpoint_version not in (1, 2, 3, 4, CHECKPOINT_VERSION):
            raise ValueError(f"unsupported checkpoint format: {payload.get('format_version')!r}")

        with self._lock:
            tokenizer = DynamicTokenizer.from_state(payload["tokenizer"])
            model_cfg = BrainConfig.from_dict(payload["model_config"])
            train_cfg = TrainConfig.from_dict(payload["train_config"])
            train_cfg.validate()

            model = BrainNetwork(model_cfg).to(self.device)
            model.load_state_dict(payload["model"])
            if model.vocab_size != tokenizer.vocab_size:
                raise ValueError("checkpoint is inconsistent: tokenizer and network vocabulary sizes differ")

            self.tokenizer = tokenizer
            self.train_config = train_cfg
            self.model = model
            self.engine = LossEngine(self.model, self.train_config, self.device)
            self.engine.load_state_dict(payload["engine"])
            self.replay = ReplayBuffer(train_cfg.replay_capacity, seed=int(payload["seed"]))
            self.replay.load_state_dict(payload["replay"])
            self._replay_source_limit = min(
                4_000_000,
                max(262_144, train_cfg.replay_capacity * model_cfg.block_size * 4),
            )
            saved_sources = payload.get("replay_sources", [])
            self._replay_sources = deque()
            self._replay_source_chars = 0
            for source in saved_sources:
                if not isinstance(source, dict) or not isinstance(source.get("text"), str):
                    continue
                text = source["text"]
                domain = str(source.get("domain", "default"))
                add_bos = bool(source.get("add_bos", True))
                add_eos = bool(source.get("add_eos", True))
                self._remember_replay_source(text, domain, add_bos, add_eos)
            if checkpoint_version == 1 and not saved_sources and len(self.replay) > 0:
                # v1 checkpoints did not save raw replay text. Decode the retained
                # windows so later BPE growth can rebuild them in the new token space.
                for window, domain in zip(self.replay._windows, self.replay._domains):
                    ids = [int(token) for token in window.tolist()]
                    text = self.tokenizer.decode(ids)
                    self._remember_replay_source(
                        text, domain,
                        bool(ids and ids[0] == BOS_ID),
                        bool(ids and ids[-1] == EOS_ID),
                    )
                logger.warning("reconstructed a bounded replay source archive from legacy token windows")
            self.sampler = self._make_sampler()
            self.history = deque((StepMetrics(**m) for m in payload["history"]), maxlen=train_cfg.history_limit)
            self.tokens_seen = int(payload["tokens_seen"])
            cursor = payload.get("data_cursor")
            self._data_cursor = cursor if isinstance(cursor, dict) else None
            self._seed = int(payload["seed"])
            rng_state = payload.get("rng_state")
            if isinstance(rng_state, dict):
                self._restore_rng_state(rng_state)
            else:
                # Older checkpoints did not retain all random streams.
                self._shuffle_gen.manual_seed(self._seed + self.global_step)
            logger.info("checkpoint loaded from %s (step %d)", path, self.global_step)

    def _capture_rng_state(self) -> Dict[str, Any]:
        """Save all random streams used by the student and its data sampling."""
        numpy_state = np.random.get_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        xpu = getattr(torch, "xpu", None)
        xpu_states = xpu.get_rng_state_all() if xpu is not None and xpu.is_available() else []
        return {
            "python": random.getstate(),
            "numpy": {
                "algorithm": str(numpy_state[0]),
                "keys": numpy_state[1].astype(np.uint32).tolist(),
                "position": int(numpy_state[2]),
                "has_gauss": int(numpy_state[3]),
                "cached_gaussian": float(numpy_state[4]),
            },
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": cuda_states,
            "torch_xpu": xpu_states,
            "shuffle_generator": self._shuffle_gen.get_state(),
        }

    def _restore_rng_state(self, state: Dict[str, Any]) -> None:
        """Restore random streams after checkpoint construction is complete."""
        self._shuffle_gen.set_state(state["shuffle_generator"])
        torch.set_rng_state(state["torch_cpu"].cpu())
        random.setstate(state["python"])
        numpy_state = state["numpy"]
        np.random.set_state((
            str(numpy_state["algorithm"]),
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        ))
        if torch.cuda.is_available() and state.get("torch_cuda"):
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available() and state.get("torch_xpu"):
            xpu.set_rng_state_all(state["torch_xpu"])

    @classmethod
    def from_preset(
        cls,
        name: str = "base",
        device: Optional[str] = None,
        seed: Optional[int] = 1337,
        max_vocab_size: int = 32768,
        ontic_monad: bool = False,
        **train_overrides: Any,
    ) -> "AutonomousBrain":
        """An empty (randomly initialised) brain of a named size, with a matching recipe.

        Sizes: tiny / small / base (~110M) / large (~510M) / xl (~1B).  Call
        ``bootstrap_tokenizer`` next, then ``feed_files``.
        """
        model_cfg = BrainConfig.preset(name)
        model_cfg.ontic_monad = bool(ontic_monad)
        overrides = dict(train_overrides)
        if name != "tiny":
            overrides.setdefault("stride", model_cfg.block_size)
        train_cfg = TrainConfig.preset(name, **overrides)
        return cls(model_cfg, train_cfg, DynamicTokenizer(max_vocab_size=max_vocab_size), device=device, seed=seed)

    @classmethod
    def from_checkpoint(cls, path: str, device: Optional[str] = None) -> "AutonomousBrain":
        """Build a brain directly from a checkpoint file."""
        brain = cls(
            model_config=BrainConfig(d_model=8, n_heads=1, n_layers=1, block_size=8),
            train_config=TrainConfig(),
            device=device,
        )
        brain.load_checkpoint(path)
        return brain
