"""Decoder-only Transformer (pre-LayerNorm, causal self-attention, tied head).

The network supports ``resize_token_embeddings`` so that its vocabulary can
grow while training continues, which is what makes the tokenizer's dynamic
expansion usable in a continual-learning loop.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IGNORE_INDEX = -100


PRESETS: Dict[str, Dict[str, int]] = {
    # Parameter labels below assume a 32,000-token vocabulary.
    "S": dict(d_model=896, n_heads=14, n_layers=12, block_size=256),     # ~145 M at 32k vocabulary
    "tiny": dict(d_model=128, n_heads=4, n_layers=4, block_size=128),      # ~4.9 M smoke tests
    "small": dict(d_model=384, n_heads=6, n_layers=6, block_size=256),     # ~23.0 M laptop / 1 small GPU
    "50m": dict(d_model=632, n_heads=8, n_layers=6, block_size=256),      # ~49.7 M with 32k vocabulary
    "base": dict(d_model=768, n_heads=12, n_layers=12, block_size=512),    # ~110.0 M single 16-24 GB GPU
    "large": dict(d_model=1280, n_heads=20, n_layers=24, block_size=1024), # ~514.5 M single 80 GB GPU
    "xl": dict(d_model=1600, n_heads=25, n_layers=32, block_size=1024),    # ~1.04 B single 80 GB GPU
}

PRESET_PARAMETER_TARGETS: Dict[str, int] = {
    "S": 145_336_576,
    "tiny": 4_905_728,
    "small": 23_033_856,
    "50m": 49_680_272,
    "base": 110_025_216,
    "large": 514_531_840,
    "xl": 1_036_547_200,
}


@dataclass
class BrainConfig:
    """Hyper-parameters of the Transformer."""

    vocab_size: int = 259
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    block_size: int = 256
    dropout: float = 0.1
    bias: bool = True
    ff_mult: int = 4
    # False: explicit lower-triangular mask + softmax (reference path).
    # True: torch scaled_dot_product_attention (same maths, fused/flash kernels).
    fused_attention: bool = True
    # Recompute block activations in the backward pass: ~30% slower, far less memory.
    grad_checkpoint: bool = False
    # Optional bounded novelty memory; legacy checkpoints leave this disabled.
    ontic_monad: bool = False
    ontic_friction_threshold: float = 0.15
    ontic_max_structures: int = 64

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if min(self.vocab_size, self.d_model, self.n_heads, self.n_layers, self.block_size, self.ff_mult) < 1:
            raise ValueError("all size parameters must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not math.isfinite(self.ontic_friction_threshold) or self.ontic_friction_threshold <= 0.0:
            raise ValueError("ontic_friction_threshold must be > 0")
        if self.ontic_max_structures < 1:
            raise ValueError("ontic_max_structures must be >= 1")

    def estimate_parameters(self, vocab_size: Optional[int] = None) -> int:
        """Exact parameter count for a given vocabulary size (default: the current one)."""
        v = self.vocab_size if vocab_size is None else vocab_size
        d, b = self.d_model, int(self.bias)
        hidden = self.ff_mult * d
        per_layer = (
            2 * 2 * d                            # two LayerNorms
            + d * 3 * d + b * 3 * d              # qkv
            + d * d + b * d                      # attention output projection
            + d * hidden + b * hidden            # MLP up
            + hidden * d + b * d                 # MLP down
        )
        return v * d + self.block_size * d + self.n_layers * per_layer + 2 * d

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BrainConfig":
        names = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in names})

    @classmethod
    def preset(cls, name: str, **overrides: Any) -> "BrainConfig":
        """Named model size; ``large`` and ``xl`` enable gradient checkpointing."""
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
        values: Dict[str, Any] = dict(PRESETS[name])
        if name in ("large", "xl"):
            values["grad_checkpoint"] = True
        values.update(overrides)
        return cls(**values)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a strict lower-triangular causal mask."""

    def __init__(self, cfg: BrainConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout_p = cfg.dropout
        self.fused = cfg.fused_attention
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch, seq, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=2)
        q = q.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        total = k.size(2)
        present = (k, v) if use_cache else None
        # Lower-triangular mask: query i (absolute position total-seq+i) sees keys <= itself.
        mask = self.causal_mask[:, :, total - seq:total, :total]

        if self.fused:
            if past is None:
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=self.dropout_p if self.training else 0.0, is_causal=True
                )
            else:
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, dropout_p=self.dropout_p if self.training else 0.0
                )
        else:
            scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            y = self.attn_drop(weights) @ v

        y = y.transpose(1, 2).contiguous().view(batch, seq, channels)
        return self.resid_drop(self.proj(y)), present


class FeedForward(nn.Module):
    """Position-wise MLP with GELU."""

    def __init__(self, cfg: BrainConfig) -> None:
        super().__init__()
        hidden = cfg.ff_mult * cfg.d_model
        self.fc = nn.Linear(cfg.d_model, hidden, bias=cfg.bias)
        self.act = nn.GELU()
        self.proj = nn.Linear(hidden, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(self.act(self.fc(x))))


class TransformerBlock(nn.Module):
    """Pre-LN block: ``x + Attn(LN(x))`` then ``x + MLP(LN(x))``."""

    def __init__(self, cfg: BrainConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = FeedForward(cfg)
        self.ontic = OnticMonad(cfg.d_model, cfg.ontic_friction_threshold,
                                cfg.ontic_max_structures) if cfg.ontic_monad else None
        self.last_metabolic_cost: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present = self.attn(self.ln1(x), past, use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        if self.ontic is not None:
            x, self.last_metabolic_cost = self.ontic(x)
        else:
            self.last_metabolic_cost = None
        return x, present


class OnticMonad(nn.Module):
    """Bounded novelty memory with a fixed phase field and measurable residual.

    The name is conceptual: ``structural_tensor`` is an online prototype table,
    ``phase_vector`` is a deterministic feature-wise modulation, and
    ``metabolic_friction`` is the RMS distance from the nearest prototype. It
    does not represent biological metabolism or consciousness.
    """

    def __init__(self, hidden_size: int, friction_threshold: float = 0.15,
                 max_structures: int = 64) -> None:
        super().__init__()
        if (hidden_size < 1 or not math.isfinite(friction_threshold)
                or friction_threshold <= 0 or max_structures < 1):
            raise ValueError("hidden_size, friction_threshold, and max_structures must be positive")
        self.hidden_size = hidden_size
        self.friction_threshold = float(friction_threshold)
        self.max_structures = int(max_structures)
        self.register_buffer("structural_tensor", torch.zeros(1, hidden_size))
        phase = torch.linspace(0.0, 2.0 * math.pi, hidden_size + 1)[:-1]
        self.register_buffer("phase_vector", phase)
        self.last_metabolic_cost: Optional[torch.Tensor] = None
        self._pending_structure: Optional[torch.Tensor] = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs) -> None:
        saved = state_dict.get(prefix + "structural_tensor")
        if torch.is_tensor(saved) and saved.ndim == 2 and saved.shape[1] == self.hidden_size:
            self.structural_tensor = torch.empty_like(saved, device=self.structural_tensor.device)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[-1] != self.hidden_size:
            raise ValueError(f"expected (batch, sequence, {self.hidden_size}) input")
        feature_states = x.detach().float().mean(dim=1)
        prototypes = self.structural_tensor.float()
        distances = (feature_states[:, None, :] - prototypes[None, :, :]).square().mean(dim=-1).sqrt()
        nearest_distances, nearest_indices = distances.min(dim=1)
        metabolic_friction = nearest_distances.mean()
        nearest = prototypes[nearest_indices].to(dtype=x.dtype).unsqueeze(1)

        if (self.training and self.structural_tensor.shape[0] < self.max_structures
                and float(metabolic_friction.item()) > self.friction_threshold):
            novel_index = int(torch.argmax(nearest_distances).item())
            self._pending_structure = feature_states[novel_index].to(
                device=self.structural_tensor.device,
                dtype=self.structural_tensor.dtype,
            ).detach()

        phase_modulation = torch.sin(self.phase_vector).to(dtype=x.dtype).view(1, 1, -1)
        friction_gate = torch.tanh(metabolic_friction / self.friction_threshold).to(dtype=x.dtype)
        updated = x + 0.05 * friction_gate * torch.tanh(x - nearest) * phase_modulation
        self.last_metabolic_cost = metabolic_friction.detach()
        return updated, self.last_metabolic_cost

    @torch.no_grad()
    def commit_pending_structure(self) -> bool:
        """Append one novel prototype after backward, never during recomputation."""
        candidate, self._pending_structure = self._pending_structure, None
        if candidate is None or self.structural_tensor.shape[0] >= self.max_structures:
            return False
        distance = (self.structural_tensor.float() - candidate.float().unsqueeze(0))
        distance = distance.square().mean(dim=-1).sqrt().min()
        if float(distance.item()) <= self.friction_threshold:
            return False
        new_row = candidate.to(device=self.structural_tensor.device,
                               dtype=self.structural_tensor.dtype).unsqueeze(0)
        self.structural_tensor = torch.cat((self.structural_tensor, new_row), dim=0)
        return True


class BrainNetwork(nn.Module):
    """GPT-style next-token predictor with a growable, weight-tied vocabulary."""

    def __init__(self, cfg: BrainConfig) -> None:
        super().__init__()
        cfg.validate()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)
        self.last_metabolic_cost: Optional[torch.Tensor] = None
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def vocab_size(self) -> int:
        return self.tok_emb.num_embeddings

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _trunk(
        self,
        idx: torch.Tensor,
        past: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
        use_cache: bool,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        _, seq = idx.shape
        past_len = 0 if past is None else past[0][0].size(2)
        if past_len + seq > self.config.block_size:
            raise ValueError(f"sequence length {past_len + seq} exceeds block_size {self.config.block_size}")
        positions = torch.arange(past_len, past_len + seq, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        presents: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            if self.config.grad_checkpoint and self.training and not use_cache:
                x, _ = checkpoint(block, x, None, False, use_reentrant=False)
            else:
                x, present = block(x, None if past is None else past[i], use_cache)
                if present is not None:
                    presents.append(present)
        costs = [block.last_metabolic_cost for block in self.blocks
                 if block.last_metabolic_cost is not None]
        self.last_metabolic_cost = torch.stack(costs).mean() if costs else None
        return self.ln_f(x), (presents if use_cache else None)

    def enable_ontic_monads(self) -> None:
        """Add parameter-free bounded novelty memories without resetting weights/optimizer."""
        for block in self.blocks:
            if block.ontic is None:
                block.ontic = OnticMonad(
                    self.config.d_model,
                    self.config.ontic_friction_threshold,
                    self.config.ontic_max_structures,
                ).to(device=self.tok_emb.weight.device, dtype=self.tok_emb.weight.dtype)
        self.config.ontic_monad = True

    @torch.no_grad()
    def commit_ontic_growth(self) -> int:
        """Commit novelty prototypes at the optimizer boundary."""
        return sum(int(block.ontic.commit_pending_structure())
                   for block in self.blocks if block.ontic is not None)

    @torch.no_grad()
    def discard_pending_ontic_growth(self) -> None:
        """Drop uncommitted novelty candidates before a new optimizer step."""
        for block in self.blocks:
            if block.ontic is not None:
                block.ontic._pending_structure = None

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``idx``: (B, T) token ids; ``targets``: (B, T) next-token ids or ``IGNORE_INDEX``.

        Right-padding is safe without a padding mask because attention is
        causal: real positions never attend to the padding that follows them.
        """
        hidden, _ = self._trunk(idx, None, False)
        logits = self.head(hidden)
        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        return logits, loss

    def forward_cached(
        self, idx: torch.Tensor, past: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Incremental decoding: feed only new tokens plus the per-layer key/value cache."""
        hidden, presents = self._trunk(idx, past, True)
        assert presents is not None
        return self.head(hidden), presents

    @torch.no_grad()
    def resize_token_embeddings(
        self, new_vocab_size: int, parents: Optional[Mapping[int, Sequence[int]]] = None
    ) -> None:
        """Grow the (tied) embedding / output matrix in place.

        New rows are initialised to the mean embedding of the token's parents
        (e.g. a merged subword starts as the average of its two halves);
        tokens without parents start at the global mean plus small noise.
        The ``Parameter`` object is preserved, so the optimizer still tracks it
        (its moment buffers must be padded separately; see ``LossEngine``).
        """
        old_size = self.vocab_size
        if new_vocab_size < old_size:
            raise ValueError("shrinking the vocabulary is not supported")
        if new_vocab_size == old_size:
            return

        weight = self.tok_emb.weight
        new_weight = torch.empty(new_vocab_size, weight.size(1), device=weight.device, dtype=weight.dtype)
        new_weight[:old_size] = weight
        mean_row = weight.mean(dim=0)
        spread = float(weight.std().item()) if old_size > 1 else 0.02
        for token_id in range(old_size, new_vocab_size):
            sources = parents.get(token_id) if parents else None
            if sources and all(0 <= s < token_id for s in sources):
                row = new_weight[list(sources)].mean(dim=0)
            else:
                row = mean_row
            new_weight[token_id] = row + 0.01 * spread * torch.randn_like(row)

        weight.data = new_weight
        weight.grad = None
        self.tok_emb.num_embeddings = new_vocab_size
        self.head.out_features = new_vocab_size
        self.config.vocab_size = new_vocab_size

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_id: Optional[int] = None,
        suppress_ids: Sequence[int] = (),
    ) -> torch.Tensor:
        """Autoregressive sampling.  ``temperature <= 0`` means greedy decoding."""
        was_training = self.training
        self.eval()
        try:
            past: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
            for _ in range(max_new_tokens):
                if idx.size(1) <= self.config.block_size:
                    feed = idx if past is None else idx[:, -1:]
                    logits, past = self.forward_cached(feed, past)
                else:  # window is full: slide it and recompute (learned positions are absolute)
                    past = None
                    logits, _ = self(idx[:, -self.config.block_size:])
                logits = logits[:, -1, :].float()
                for banned in suppress_ids:
                    if 0 <= banned < logits.size(-1):
                        logits[:, banned] = float("-inf")
                if temperature <= 0.0:
                    next_id = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, logits.size(-1))
                        threshold = torch.topk(logits, k).values[:, -1:]
                        logits = logits.masked_fill(logits < threshold, float("-inf"))
                    probs = F.softmax(logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, next_id], dim=1)
                if eos_id is not None and bool((next_id == eos_id).all()):
                    break
        finally:
            if was_training:
                self.train()
        return idx
