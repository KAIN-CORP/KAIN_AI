"""Rehearsal memory, intake buffer and the optimisation ("loss") engine.

Contents
--------
* ``chunk_tokens`` / ``collate_windows``  - turn token streams into training batches.
* ``ReplayBuffer``     - reservoir-sampled experience replay with per-domain balancing.
* ``IntakeBuffer``     - thread-safe FIFO that external "eyes" push raw text into.
* ``RehearsalSampler`` - mixes fresh windows with replayed ones (default 70 / 30).
* ``ContinualLRScheduler`` - cosine schedule with warm restarts and loss-surprise restarts.
* ``LossEngine``       - AdamW + scheduler + gradient clipping + non-finite guards.
"""

from __future__ import annotations

import contextlib
import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Any, ContextManager, Deque, Dict, List, Optional, Sequence, Tuple

import torch

from network import IGNORE_INDEX, BrainNetwork


# ====================================================================== #
# Configuration
# ====================================================================== #
@dataclass
class TrainConfig:
    """Everything that controls how the brain learns from a stream."""

    batch_size: int = 16                  # windows per micro-batch
    grad_accum_steps: int = 1             # micro-batches per optimizer update
    replay_fraction: float = 0.3          # share of each batch drawn from rehearsal memory
    replay_capacity: int = 4096           # number of token windows retained
    balance_domains: bool = True          # sample replay evenly across domains
    stride: Optional[int] = None          # window stride in tokens (None -> block_size // 2)
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_steps: int = 20
    cycle_steps: int = 1000               # length of the first cosine cycle
    cycle_mult: float = 1.5               # each later cycle is this much longer
    surprise_threshold: float = 0.3       # fast/slow loss EMA ratio that triggers a restart
    restart_cooldown: int = 200           # minimum steps between automatic restarts
    max_steps_per_feed: Optional[int] = None
    log_every: int = 10
    history_limit: int = 20000
    use_amp: Optional[bool] = None        # None -> bf16 autocast on supported CUDA/XPU

    def validate(self) -> None:
        if self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1")
        if not 0.0 <= self.replay_fraction < 1.0:
            raise ValueError("replay_fraction must be in [0, 1)")
        if self.replay_capacity < 1:
            raise ValueError("replay_capacity must be >= 1")
        if self.stride is not None and self.stride < 1:
            raise ValueError("stride must be >= 1")
        if self.learning_rate <= 0 or self.min_learning_rate < 0:
            raise ValueError("learning rates must be positive")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive")
        if self.cycle_steps < 2 or self.warmup_steps < 0 or self.cycle_mult < 1.0:
            raise ValueError("invalid scheduler cycle settings")


    @classmethod
    def preset(cls, name: str, **overrides: Any) -> "TrainConfig":
        """Training recipe matched to ``BrainConfig.preset(name)``."""
        recipes: Dict[str, Dict[str, Any]] = {
            "S": dict(batch_size=1, grad_accum_steps=4, learning_rate=3e-4, min_learning_rate=3e-5,
                      warmup_steps=10, cycle_steps=2000, replay_capacity=2048, log_every=10,
                      use_amp=True),
            "tiny": dict(batch_size=8, grad_accum_steps=1, learning_rate=1.5e-3, min_learning_rate=1.5e-4,
                         warmup_steps=10, cycle_steps=400, replay_capacity=512, log_every=20),
            "small": dict(batch_size=32, grad_accum_steps=2, learning_rate=1e-3, min_learning_rate=1e-4,
                          warmup_steps=200, cycle_steps=10000, replay_capacity=20000, log_every=50),
            "50m": dict(batch_size=4, grad_accum_steps=2, learning_rate=3e-4, min_learning_rate=3e-5,
                        warmup_steps=10, cycle_steps=2000, replay_capacity=2048, log_every=10,
                        use_amp=True),
            "base": dict(batch_size=16, grad_accum_steps=8, learning_rate=6e-4, min_learning_rate=6e-5,
                         warmup_steps=500, cycle_steps=30000, replay_capacity=50000, log_every=50),
            "large": dict(batch_size=8, grad_accum_steps=32, learning_rate=3e-4, min_learning_rate=3e-5,
                          warmup_steps=1000, cycle_steps=60000, replay_capacity=100000, log_every=25),
            "xl": dict(batch_size=4, grad_accum_steps=64, learning_rate=2.5e-4, min_learning_rate=2.5e-5,
                       warmup_steps=2000, cycle_steps=100000, replay_capacity=100000, log_every=10),
        }
        if name not in recipes:
            raise ValueError(f"unknown preset {name!r}; choose from {sorted(recipes)}")
        values = dict(recipes[name])
        values.update(overrides)
        return cls(**values)

    def to_dict(self) -> Dict[str, Any]:
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data["betas"] = list(self.betas)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in known}
        if "betas" in clean:
            clean["betas"] = (float(clean["betas"][0]), float(clean["betas"][1]))
        return cls(**clean)


# ====================================================================== #
# Windowing and batching
# ====================================================================== #
def chunk_tokens(tokens: Sequence[int], window: int, stride: int) -> List[torch.Tensor]:
    """Split a token stream into overlapping windows of ``window + 1`` ids.

    The extra id provides the shifted targets.  The final window is aligned to
    the end of the stream so that no short, padded tail window is produced
    unless the whole stream is shorter than one window.
    """
    if window < 1 or stride < 1:
        raise ValueError("window and stride must be >= 1")
    total = len(tokens)
    if total < 2:
        return []
    size = window + 1
    if total <= size:
        return [torch.tensor(list(tokens), dtype=torch.int32)]
    starts = list(range(0, total - size + 1, stride))
    if starts[-1] != total - size:
        starts.append(total - size)
    return [torch.tensor(list(tokens[s:s + size]), dtype=torch.int32) for s in starts]


def collate_windows(windows: Sequence[torch.Tensor], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stack windows into (inputs, targets); right-pad inputs, mask padded targets."""
    if not windows:
        raise ValueError("cannot collate an empty batch")
    lengths = [int(w.numel()) - 1 for w in windows]
    if min(lengths) < 1:
        raise ValueError("every window needs at least two tokens")
    width = max(lengths)
    inputs = torch.full((len(windows), width), pad_id, dtype=torch.long)
    targets = torch.full((len(windows), width), IGNORE_INDEX, dtype=torch.long)
    for row, (window, length) in enumerate(zip(windows, lengths)):
        w = window.to(torch.long)
        inputs[row, :length] = w[:-1]
        targets[row, :length] = w[1:]
    return inputs, targets


# ====================================================================== #
# Experience replay
# ====================================================================== #
class ReplayBuffer:
    """Reservoir-sampled (Algorithm R) store of token windows with domain tags.

    After ``n`` windows have been offered, each one is retained with equal
    probability ``capacity / n``, so the buffer is a uniform sample of the
    *entire* history, not just the recent past.  Domain tags allow sampling
    that is balanced across domains even when one domain dominates the stream.
    """

    def __init__(self, capacity: int, seed: int = 0) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.n_seen = 0
        self._seed = seed
        self._rng = random.Random(seed)
        self._windows: List[torch.Tensor] = []
        self._domains: List[str] = []
        self._by_domain: Dict[str, List[int]] = {}
        self._position: List[int] = []   # slot -> index inside its domain list
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._windows)

    def domains(self) -> Dict[str, int]:
        with self._lock:
            return {d: len(slots) for d, slots in self._by_domain.items() if slots}

    def _attach(self, slot: int, domain: str) -> None:
        slots = self._by_domain.setdefault(domain, [])
        slots.append(slot)
        self._domains[slot] = domain
        self._position[slot] = len(slots) - 1

    def _detach(self, slot: int) -> None:
        slots = self._by_domain[self._domains[slot]]
        pos = self._position[slot]
        last = slots[-1]
        slots[pos] = last
        self._position[last] = pos
        slots.pop()

    def add(self, window: torch.Tensor, domain: str = "default") -> bool:
        """Offer one window to the reservoir; returns True if it was stored."""
        stored = window.detach().to(torch.int32).clone()
        with self._lock:
            self.n_seen += 1
            if len(self._windows) < self.capacity:
                slot = len(self._windows)
                self._windows.append(stored)
                self._domains.append("")
                self._position.append(0)
                self._attach(slot, domain)
                return True
            slot = self._rng.randrange(self.n_seen)
            if slot < self.capacity:
                self._detach(slot)
                self._windows[slot] = stored
                self._attach(slot, domain)
                return True
            return False

    def add_many(self, windows: Sequence[torch.Tensor], domain: str = "default") -> int:
        return sum(1 for w in windows if self.add(w, domain))

    def sample(self, n: int, balance_domains: bool = True) -> List[torch.Tensor]:
        """Draw up to ``n`` distinct windows (fewer if the buffer is smaller)."""
        with self._lock:
            budget = min(n, len(self._windows))
            if budget <= 0:
                return []
            if not balance_domains or len(self._by_domain) <= 1:
                slots = self._rng.sample(range(len(self._windows)), budget)
                return [self._windows[s] for s in slots]

            active = [d for d, slots in self._by_domain.items() if slots]
            quota = {d: 0 for d in active}
            remaining = budget
            while remaining > 0 and active:
                self._rng.shuffle(active)
                for domain in list(active):
                    if remaining == 0:
                        break
                    if quota[domain] < len(self._by_domain[domain]):
                        quota[domain] += 1
                        remaining -= 1
                    else:
                        active.remove(domain)
            picked: List[torch.Tensor] = []
            for domain, count in quota.items():
                for slot in self._rng.sample(self._by_domain[domain], count):
                    picked.append(self._windows[slot])
            self._rng.shuffle(picked)
            return picked

    # -- persistence ----------------------------------------------------- #
    def state_dict(self) -> Dict[str, Any]:
        with self._lock:
            if self._windows:
                flat = torch.cat(self._windows)
                lengths = torch.tensor([w.numel() for w in self._windows], dtype=torch.long)
            else:
                flat = torch.empty(0, dtype=torch.int32)
                lengths = torch.empty(0, dtype=torch.long)
            return {
                "capacity": self.capacity,
                "n_seen": self.n_seen,
                "seed": self._seed,
                "flat": flat,
                "lengths": lengths,
                "domains": list(self._domains),
                "rng_state": self._rng.getstate(),
            }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self.capacity = int(state["capacity"])
            self.n_seen = int(state["n_seen"])
            self._seed = int(state["seed"])
            self._rng = random.Random()
            if "rng_state" in state:
                self._rng.setstate(state["rng_state"])
            else:
                # Older checkpoints only stored the seed and number of offers.
                self._rng.seed(self._seed + self.n_seen)
            lengths = [int(x) for x in state["lengths"].tolist()]
            pieces = torch.split(state["flat"], lengths) if lengths else ()
            self._windows = [p.clone() for p in pieces]
            self._domains = [""] * len(self._windows)
            self._position = [0] * len(self._windows)
            self._by_domain = {}
            for slot, domain in enumerate(state["domains"]):
                self._attach(slot, str(domain))


# ====================================================================== #
# Intake buffer for external producers (headless-browser "eyes")
# ====================================================================== #
@dataclass
class IntakeItem:
    text: str
    domain: str = "default"
    source: str = ""
    timestamp: float = field(default_factory=time.time)


class IntakeBuffer:
    """Thread-safe bounded FIFO between data producers and the brain.

    Producers call ``push``; the brain (or a scheduler thread) calls ``drain``.
    When the bound is exceeded the *oldest* items are dropped and counted.
    """

    def __init__(self, max_items: int = 1024) -> None:
        if max_items < 1:
            raise ValueError("max_items must be >= 1")
        self._items: Deque[IntakeItem] = deque()
        self._max_items = max_items
        self._lock = threading.Lock()
        self.dropped = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def push(self, text: str, domain: str = "default", source: str = "") -> None:
        if not text or not text.strip():
            return
        with self._lock:
            self._items.append(IntakeItem(text=text, domain=domain, source=source))
            while len(self._items) > self._max_items:
                self._items.popleft()
                self.dropped += 1

    def drain(self, max_items: Optional[int] = None) -> List[IntakeItem]:
        with self._lock:
            count = len(self._items) if max_items is None else min(max_items, len(self._items))
            return [self._items.popleft() for _ in range(count)]


# ====================================================================== #
# Rehearsal batch mixing
# ====================================================================== #
class RehearsalSampler:
    """Combines fresh stream windows with replayed history."""

    def __init__(self, buffer: ReplayBuffer, batch_size: int, replay_fraction: float, balance_domains: bool) -> None:
        self.buffer = buffer
        self.batch_size = batch_size
        self.replay_fraction = replay_fraction
        self.balance_domains = balance_domains

    def _replay_target(self) -> int:
        if self.replay_fraction <= 0.0 or self.batch_size < 2:
            return 0
        return min(self.batch_size - 1, max(1, round(self.batch_size * self.replay_fraction)))

    def new_per_batch(self) -> int:
        """Number of fresh windows per full batch (all of them while memory is empty)."""
        if len(self.buffer) == 0:
            return self.batch_size
        return self.batch_size - self._replay_target()

    def mix(self, fresh: Sequence[torch.Tensor]) -> Tuple[List[torch.Tensor], int, int]:
        """Return ``(batch, n_fresh, n_replay)`` keeping the target new/replay ratio."""
        n_fresh = len(fresh)
        n_replay = 0
        if self._replay_target() > 0 and len(self.buffer) > 0 and n_fresh > 0:
            full_fresh = self.batch_size - self._replay_target()
            if n_fresh >= full_fresh:
                n_replay = self._replay_target()
            else:
                ratio = self.replay_fraction / (1.0 - self.replay_fraction)
                n_replay = max(1, round(n_fresh * ratio))
        replay = self.buffer.sample(n_replay, self.balance_domains) if n_replay else []
        return list(fresh) + replay, n_fresh, len(replay)


# ====================================================================== #
# Learning-rate schedule
# ====================================================================== #
class ContinualLRScheduler:
    """Linear warm-up, cosine decay, warm restarts, and surprise-triggered restarts.

    A fixed decay-to-zero schedule is wrong for an endless stream, so the
    schedule restarts periodically (``cycle_mult`` stretches later cycles).  It
    also compares a fast and a slow moving average of the training loss; when
    the fast one jumps above the slow one by ``surprise_threshold`` (typical of
    a new domain arriving) it restarts early so the model can adapt quickly.
    """

    def __init__(
        self,
        base_lr: float,
        min_lr: float,
        warmup_steps: int,
        cycle_steps: int,
        cycle_mult: float = 1.0,
        surprise_threshold: float = 0.3,
        restart_cooldown: int = 200,
        fast_beta: float = 0.8,
        slow_beta: float = 0.98,
    ) -> None:
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.initial_cycle_steps = cycle_steps
        self.cycle_mult = cycle_mult
        self.surprise_threshold = surprise_threshold
        self.restart_cooldown = restart_cooldown
        self.fast_beta = fast_beta
        self.slow_beta = slow_beta
        self.cycle_len = cycle_steps
        self.pos = 0
        self.global_step = 0
        self.cycle_index = 0
        self.last_restart_step = 0
        self.peak_scale = 1.0
        self.fast_ema: Optional[float] = None
        self.slow_ema: Optional[float] = None

    def current_lr(self) -> float:
        peak = self.base_lr * self.peak_scale
        floor = min(self.min_lr, peak)
        if self.warmup_steps > 0 and self.pos < self.warmup_steps:
            return max(floor, peak * (self.pos + 1) / self.warmup_steps)
        decay_len = max(1, self.cycle_len - self.warmup_steps)
        progress = min(1.0, max(0.0, (self.pos - self.warmup_steps) / decay_len))
        return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))

    def restart(self, peak_scale: float = 1.0) -> None:
        """Begin a fresh warm-up + decay cycle immediately."""
        self.pos = 0
        self.peak_scale = peak_scale
        self.last_restart_step = self.global_step
        self.fast_ema = self.slow_ema
        self.cycle_index += 1

    def step(self, loss: float) -> bool:
        """Advance one optimiser step; returns True if a restart was triggered."""
        self.global_step += 1
        self.pos += 1
        if self.fast_ema is None or self.slow_ema is None:
            self.fast_ema = loss
            self.slow_ema = loss
        else:
            self.fast_ema = self.fast_beta * self.fast_ema + (1 - self.fast_beta) * loss
            self.slow_ema = self.slow_beta * self.slow_ema + (1 - self.slow_beta) * loss

        if self.pos >= self.cycle_len:
            self.cycle_len = max(self.warmup_steps + 2, int(self.cycle_len * self.cycle_mult))
            self.pos = 0
            self.peak_scale = 1.0
            self.cycle_index += 1
            self.last_restart_step = self.global_step
            return True

        cooled_down = self.global_step - self.last_restart_step >= self.restart_cooldown
        if cooled_down and self.fast_ema > self.slow_ema * (1.0 + self.surprise_threshold):
            self.restart()
            return True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "cycle_len": self.cycle_len,
            "pos": self.pos,
            "global_step": self.global_step,
            "cycle_index": self.cycle_index,
            "last_restart_step": self.last_restart_step,
            "peak_scale": self.peak_scale,
            "fast_ema": -1.0 if self.fast_ema is None else self.fast_ema,
            "slow_ema": -1.0 if self.slow_ema is None else self.slow_ema,
            "has_ema": self.fast_ema is not None,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.cycle_len = int(state["cycle_len"])
        self.pos = int(state["pos"])
        self.global_step = int(state["global_step"])
        self.cycle_index = int(state["cycle_index"])
        self.last_restart_step = int(state["last_restart_step"])
        self.peak_scale = float(state["peak_scale"])
        has_ema = bool(state["has_ema"])
        self.fast_ema = float(state["fast_ema"]) if has_ema else None
        self.slow_ema = float(state["slow_ema"]) if has_ema else None


# ====================================================================== #
# Optimisation engine
# ====================================================================== #
@dataclass
class StepResult:
    loss: float
    grad_norm: float
    lr: float
    skipped: bool
    restarted: bool
    metabolic_cost: Optional[float] = None


class LossEngine:
    """Owns AdamW and the LR schedule; performs guarded optimisation steps."""

    def __init__(self, model: BrainNetwork, cfg: TrainConfig, device: torch.device) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        if cfg.use_amp is None:
            self.use_amp = self._bf16_autocast_supported(device.type)
        else:
            self.use_amp = bool(cfg.use_amp)
        self.optimizer = self._build_optimizer()
        self.scheduler = ContinualLRScheduler(
            base_lr=cfg.learning_rate,
            min_lr=cfg.min_learning_rate,
            warmup_steps=cfg.warmup_steps,
            cycle_steps=cfg.cycle_steps,
            cycle_mult=cfg.cycle_mult,
            surprise_threshold=cfg.surprise_threshold,
            restart_cooldown=cfg.restart_cooldown,
        )

    @staticmethod
    def _bf16_autocast_supported(device_type: str) -> bool:
        """Enable the fast default only when the selected accelerator supports BF16."""
        if device_type not in ("cuda", "xpu"):
            return False
        backend = getattr(torch, device_type, None)
        is_available = getattr(backend, "is_available", None)
        is_bf16_supported = getattr(backend, "is_bf16_supported", None)
        return bool(
            callable(is_available)
            and is_available()
            and callable(is_bf16_supported)
            and is_bf16_supported()
        )

    def _build_optimizer(self) -> torch.optim.AdamW:
        decay: List[torch.nn.Parameter] = []
        no_decay: List[torch.nn.Parameter] = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2 and not name.startswith(("tok_emb", "pos_emb")):
                decay.append(param)
            else:
                no_decay.append(param)
        groups = [
            {"params": decay, "weight_decay": self.cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            groups, lr=self.cfg.learning_rate, betas=self.cfg.betas, fused=True if self.device.type == "cuda" else None
        )

    def on_parameters_resized(self) -> None:
        """Zero-pad optimizer moment buffers whose parameter grew (vocab expansion)."""
        for param, state in self.optimizer.state.items():
            for key, value in list(state.items()):
                if torch.is_tensor(value) and value.dim() > 0 and value.shape != param.shape:
                    padded = torch.zeros_like(param)
                    rows = min(value.size(0), param.size(0))
                    # Checkpoint tensors load on CPU while the model may live on
                    # XPU/CUDA, so move the rows onto the parameter's device.
                    padded[:rows] = value[:rows].to(device=padded.device, dtype=padded.dtype)
                    state[key] = padded

    def _autocast(self) -> ContextManager[Any]:
        if self.use_amp:
            return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def train_step(self, micro_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> StepResult:
        """One optimizer update accumulated over ``micro_batches`` (inputs, targets).

        Cross-entropy loss, gradient averaging across micro-batches, global
        gradient-norm clipping, and a guard that skips the update entirely if
        the loss or gradient is not finite.
        """
        if not micro_batches:
            raise ValueError("train_step needs at least one micro-batch")
        self.model.train()
        lr = self.scheduler.current_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        self.optimizer.zero_grad(set_to_none=True)
        discard_growth = getattr(self.model, "discard_pending_ontic_growth", None)
        if callable(discard_growth):
            discard_growth()
        count = len(micro_batches)
        total_loss = 0.0
        metabolic_costs: List[torch.Tensor] = []

        def mean_metabolic_cost() -> Optional[float]:
            return float(torch.stack(metabolic_costs).mean().item()) if metabolic_costs else None

        for inputs, targets in micro_batches:
            with self._autocast():
                _, loss = self.model(inputs, targets)
            cost = getattr(self.model, "last_metabolic_cost", None)
            if torch.is_tensor(cost):
                metabolic_costs.append(cost.detach().float())
            if loss is None or not torch.isfinite(loss):
                self.optimizer.zero_grad(set_to_none=True)
                return StepResult(float("nan"), float("nan"), lr, True, False, mean_metabolic_cost())
            (loss / count).backward()
            total_loss += float(loss.item())

        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        grad_norm_value = float(grad_norm.item())
        mean_loss = total_loss / count
        if not math.isfinite(grad_norm_value):
            self.optimizer.zero_grad(set_to_none=True)
            return StepResult(mean_loss, grad_norm_value, lr, True, False, mean_metabolic_cost())

        self.optimizer.step()
        commit_growth = getattr(self.model, "commit_ontic_growth", None)
        if callable(commit_growth):
            commit_growth()
        self.optimizer.zero_grad(set_to_none=True)
        restarted = self.scheduler.step(mean_loss)
        return StepResult(mean_loss, grad_norm_value, lr, False, restarted, mean_metabolic_cost())

    def state_dict(self) -> Dict[str, Any]:
        return {"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        # A checkpoint may have been written before the vocabulary grew; its
        # Adam moment buffers are then too small and the first optimizer step
        # crashes. Reconcile them (zero-padded) before any training happens.
        self.on_parameters_resized()
