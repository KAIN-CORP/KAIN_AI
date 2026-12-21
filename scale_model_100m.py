"""Scale KAIN's 87.70M (12-layer) checkpoint to 101.88M (14-layer) via warm-start.

Preserves tok_emb, pos_emb, ln_f, blocks.0..11, DynamicTokenizer, ReplayBuffer,
replay sources, training history, tokens_seen, and scheduler step continuity
(CHECKPOINT_VERSION = 5), while adding near-identity initialized blocks.12..13.

Saves strictly to checkpoints_backup/kain_100m_scaled_init.pt without touching
kain_100m_checkpoint.pt or KAIN_STATE/latest_checkpoint.json.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import sys
from collections import deque
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENV_LIB_BIN = BASE_DIR / "venv" / "Library" / "bin"
VENV_SCRIPTS = BASE_DIR / "venv" / "Scripts"
for _p in (VENV_SCRIPTS, VENV_LIB_BIN):
    if _p.exists():
        os.environ["PATH"] = str(_p) + os.pathsep + os.environ.get("PATH", "")
if VENV_LIB_BIN.exists() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(VENV_LIB_BIN))

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import torch
import torch.nn as nn

from core import CHECKPOINT_VERSION, AutonomousBrain
from memory import LossEngine, ReplayBuffer
from network import BrainConfig
from tokenizer import DynamicTokenizer


BACKUP_87M_PATH = BASE_DIR / "checkpoints_backup" / "kain_100m_checkpoint_87.7m_backup.pt"
SCALED_INIT_PATH = BASE_DIR / "checkpoints_backup" / "kain_100m_scaled_init.pt"
TARGET_LAYERS = 14


def _init_added_block(block: nn.Module, generator: torch.Generator) -> None:
    """Initialize a newly added pre-LN TransformerBlock as a near-identity refinement."""
    nn.init.ones_(block.ln1.weight)
    nn.init.zeros_(block.ln1.bias)
    nn.init.ones_(block.ln2.weight)
    nn.init.zeros_(block.ln2.bias)

    nn.init.normal_(block.attn.qkv.weight, mean=0.0, std=0.02, generator=generator)
    if block.attn.qkv.bias is not None:
        nn.init.zeros_(block.attn.qkv.bias)

    nn.init.normal_(block.mlp.fc.weight, mean=0.0, std=0.02, generator=generator)
    if block.mlp.fc.bias is not None:
        nn.init.zeros_(block.mlp.fc.bias)

    # Small residual output projections so added layers begin near-identity.
    nn.init.normal_(block.attn.proj.weight, mean=0.0, std=0.002, generator=generator)
    if block.attn.proj.bias is not None:
        nn.init.zeros_(block.attn.proj.bias)

    nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=0.002, generator=generator)
    if block.mlp.proj.bias is not None:
        nn.init.zeros_(block.mlp.proj.bias)


def scale_checkpoint(
    src_path: Path = BACKUP_87M_PATH,
    dst_path: Path = SCALED_INIT_PATH,
    target_layers: int = TARGET_LAYERS,
) -> dict:
    if not src_path.exists():
        raise FileNotFoundError(f"Source 87.7M backup checkpoint not found: {src_path}")

    print(f"Loading 87.7M backup checkpoint on CPU: {src_path}")
    src_brain = AutonomousBrain.from_checkpoint(str(src_path), device="cpu")
    src_cfg = src_brain.model.config
    src_params = src_brain.model.num_parameters()
    print(
        f"Source model: {src_params:,} params | n_layers={src_cfg.n_layers} | "
        f"d_model={src_cfg.d_model} | n_heads={src_cfg.n_heads} | "
        f"block_size={src_cfg.block_size} | vocab_size={src_cfg.vocab_size}"
    )

    if target_layers <= src_cfg.n_layers:
        raise ValueError(f"target_layers ({target_layers}) must exceed source n_layers ({src_cfg.n_layers})")

    scaled_cfg = BrainConfig(
        vocab_size=src_brain.tokenizer.vocab_size,
        d_model=768,
        n_heads=12,
        n_layers=target_layers,
        block_size=512,
        dropout=0.1,
        bias=True,
        ff_mult=4,
        fused_attention=True,
        grad_checkpoint=False,
        ontic_monad=bool(src_cfg.ontic_monad),
        ontic_friction_threshold=src_cfg.ontic_friction_threshold,
        ontic_max_structures=src_cfg.ontic_max_structures,
    )
    scaled_cfg.validate()

    preserved_tokenizer = DynamicTokenizer.from_state(src_brain.tokenizer.to_state())
    preserved_train_cfg = copy.deepcopy(src_brain.train_config)
    scaled_brain = AutonomousBrain(
        model_config=scaled_cfg,
        train_config=preserved_train_cfg,
        tokenizer=preserved_tokenizer,
        device="cpu",
        seed=src_brain._seed,
    )

    src_sd = src_brain.model.state_dict()
    with torch.no_grad():
        scaled_brain.model.tok_emb.weight.copy_(src_sd["tok_emb.weight"])
        scaled_brain.model.pos_emb.weight.copy_(src_sd["pos_emb.weight"])
        scaled_brain.model.ln_f.weight.copy_(src_sd["ln_f.weight"])
        scaled_brain.model.ln_f.bias.copy_(src_sd["ln_f.bias"])

        for layer_idx in range(src_cfg.n_layers):
            prefix = f"blocks.{layer_idx}."
            block_sd = {
                k[len(prefix):]: v
                for k, v in src_sd.items()
                if k.startswith(prefix)
            }
            scaled_brain.model.blocks[layer_idx].load_state_dict(block_sd)

        init_gen = torch.Generator(device="cpu")
        init_gen.manual_seed(src_brain._seed + 100_000)
        for layer_idx in range(src_cfg.n_layers, target_layers):
            _init_added_block(scaled_brain.model.blocks[layer_idx], init_gen)

        # Explicitly re-tie output head to token embeddings.
        scaled_brain.model.head.weight = scaled_brain.model.tok_emb.weight

    # Matched LossEngine for the 14-layer parameter list, preserving scheduler continuity.
    scaled_brain.engine = LossEngine(scaled_brain.model, scaled_brain.train_config, torch.device("cpu"))
    scaled_brain.engine.scheduler.load_state_dict(src_brain.engine.scheduler.state_dict())

    # Copy replay buffer, replay sources, history, tokens_seen, and cursor.
    scaled_brain.replay = ReplayBuffer(scaled_brain.train_config.replay_capacity, seed=src_brain._seed)
    scaled_brain.replay.load_state_dict(src_brain.replay.state_dict())
    scaled_brain._replay_sources = deque(src_brain._replay_sources)
    scaled_brain._replay_source_chars = src_brain._replay_source_chars
    scaled_brain.sampler = scaled_brain._make_sampler()
    scaled_brain.history = deque(src_brain.history, maxlen=scaled_brain.train_config.history_limit)
    scaled_brain.tokens_seen = int(src_brain.tokens_seen)
    scaled_brain._data_cursor = copy.deepcopy(src_brain._data_cursor)

    scaled_params = scaled_brain.model.num_parameters()
    assert scaled_params >= 100_000_000, f"Expected >= 100M params, got {scaled_params}"
    assert scaled_brain.model.head.weight is scaled_brain.model.tok_emb.weight, "Weight tying failed"

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    scaled_brain.save_checkpoint(str(dst_path))
    print(f"Saved scaled {scaled_params:,} ({scaled_params / 1e6:.2f}M) checkpoint -> {dst_path}")

    # Verification pass 1: reload on CPU and confirm exact weight transfer and metadata.
    raw_payload = torch.load(str(dst_path), map_location="cpu", weights_only=True)
    assert int(raw_payload["format_version"]) == CHECKPOINT_VERSION
    reloaded = AutonomousBrain.from_checkpoint(str(dst_path), device="cpu")
    reloaded_params = reloaded.model.num_parameters()
    assert reloaded_params == scaled_params
    assert reloaded.model.head.weight is reloaded.model.tok_emb.weight
    assert reloaded.tokens_seen == src_brain.tokens_seen
    assert reloaded.global_step == src_brain.global_step
    assert len(reloaded.replay) == len(src_brain.replay)
    assert len(reloaded._replay_sources) == len(src_brain._replay_sources)
    assert len(reloaded.history) == len(src_brain.history)

    rel_sd = reloaded.model.state_dict()
    for key in ("tok_emb.weight", "pos_emb.weight", "ln_f.weight", "ln_f.bias"):
        assert torch.equal(rel_sd[key], src_sd[key]), f"Mismatch in warm-started tensor {key}"
    for layer_idx in range(src_cfg.n_layers):
        prefix = f"blocks.{layer_idx}."
        for key, val in src_sd.items():
            if key.startswith(prefix):
                assert torch.equal(rel_sd[key], val), f"Mismatch in warm-started tensor {key}"

    # Verification pass 2: clean forward pass on XPU (or fallback check).
    has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    assert has_xpu, "Intel XPU is expected to be available for verification"
    xpu_name = torch.xpu.get_device_name(0)
    xpu_brain = AutonomousBrain.from_checkpoint(str(dst_path), device="xpu")
    xpu_brain.model.eval()
    sample_prompt = "User: What is the capital of India?\nKAIN: "
    ids = xpu_brain.tokenizer.encode(sample_prompt)
    inp = torch.tensor([ids], dtype=torch.long, device=xpu_brain.device)
    tgt = inp.clone()
    with torch.no_grad():
        with torch.autocast(device_type="xpu", dtype=torch.bfloat16):
            logits, loss = xpu_brain.model(inp, tgt)
        assert torch.isfinite(logits).all(), "Non-finite logits on XPU forward pass"
        assert loss is not None and torch.isfinite(loss), "Non-finite loss on XPU forward pass"
        reply = xpu_brain.generate(sample_prompt, max_new_tokens=16, temperature=0.0)

    print(
        f"VERIFIED scaled checkpoint: {reloaded_params:,} unique weights | "
        f"format_version={raw_payload['format_version']} | "
        f"tokens_seen={reloaded.tokens_seen} | global_step={reloaded.global_step} | "
        f"replay={len(reloaded.replay)} | XPU={xpu_name} | "
        f"logits_shape={tuple(logits.shape)} | xpu_loss={float(loss.item()):.4f} | "
        f"greedy_smoke={reply!r}"
    )

    return {
        "source_params": src_params,
        "scaled_params": reloaded_params,
        "checkpoint_bytes": dst_path.stat().st_size,
        "format_version": int(raw_payload["format_version"]),
        "tokens_seen": reloaded.tokens_seen,
        "global_step": reloaded.global_step,
        "replay_len": len(reloaded.replay),
        "xpu_device": xpu_name,
        "logits_shape": list(logits.shape),
        "xpu_loss": float(loss.item()),
    }


if __name__ == "__main__":
    scale_checkpoint()
