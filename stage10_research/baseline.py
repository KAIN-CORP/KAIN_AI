"""
Stage 10 — Part 1: Standardized Baseline Evaluation
===================================================
Evaluates all 4 preserved foundation checkpoints using identical:
- Tokenizer (foundation_programme/data/tokenizer.json)
- Fixed deterministic validation token slices (val_tokens.pt)
- Fixed held-out SFT validation split & capability prompts
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from network import BrainConfig, BrainNetwork, IGNORE_INDEX
from state_manager import detect_best_device
from tokenizer import DynamicTokenizer, PAD_ID

FP_DIR = ROOT / "foundation_programme"
DATA_DIR = FP_DIR / "data"
CKPT_DIR = FP_DIR / "checkpoints"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def fixed_lm_eval(model: BrainNetwork, val_tokens: torch.Tensor, block_size: int, device: torch.device) -> Tuple[float, float]:
    """Deterministic non-overlapping evaluation over fixed validation slices."""
    model.eval()
    losses = []
    stride = block_size
    max_slices = 40
    for idx in range(0, min(len(val_tokens) - block_size - 1, max_slices * stride), stride):
        x = val_tokens[idx : idx + block_size].unsqueeze(0).to(device)
        y = val_tokens[idx + 1 : idx + 1 + block_size].unsqueeze(0).to(device)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    mean_nll = sum(losses) / max(len(losses), 1)
    return round(mean_nll, 4), round(math.exp(min(mean_nll, 20.0)), 2)


@torch.no_grad()
def fixed_sft_eval(model: BrainNetwork, tok: DynamicTokenizer, device: torch.device, block_size: int) -> float:
    """Deterministic target-masked SFT loss on a fixed 60-item held-out split."""
    master = json.loads((ROOT / "data" / "kain_master_corpus.json").read_text(encoding="utf-8"))
    heldout = master[-60:]
    model.eval()
    losses = []
    for it in heldout:
        p_ids = tok.encode(f"User: {it['prompt'].strip()}\nKAIN: ")
        r_ids = tok.encode(it["response"].strip()) + [tok.eos_id]
        full = (p_ids + r_ids)[:block_size]
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = full[1:]
        for i in range(min(len(p_ids) - 1, len(y))):
            y[i] = IGNORE_INDEX
        yt = torch.tensor([y], dtype=torch.long, device=device)
        _, loss = model(x, yt)
        losses.append(float(loss.item()))
    return round(sum(losses) / max(len(losses), 1), 4)


def run_baseline() -> Dict[str, object]:
    device, backend = detect_best_device()
    tok = DynamicTokenizer.from_state(json.loads((DATA_DIR / "tokenizer.json").read_text(encoding="utf-8")))
    val_tokens = torch.load(DATA_DIR / "val_tokens.pt", map_location="cpu")

    ckpts = [
        ("untrained_init", CKPT_DIR / "untrained_init.pt"),
        ("ckpt_pretrain_best", CKPT_DIR / "ckpt_pretrain_best.pt"),
        ("ckpt_sft_best", CKPT_DIR / "ckpt_sft_best.pt"),
        ("ckpt_constitutional", CKPT_DIR / "ckpt_constitutional.pt"),
    ]

    results = {}
    for name, path in ckpts:
        ckpt = torch.load(path, map_location="cpu")
        cfg = BrainConfig.from_dict(ckpt["config"])
        model = BrainNetwork(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        lm_loss, lm_ppl = fixed_lm_eval(model, val_tokens, cfg.block_size, device)
        sft_loss = fixed_sft_eval(model, tok, device, cfg.block_size)
        results[name] = {
            "path": str(path),
            "params": model.num_parameters(),
            "lm_val_loss": lm_loss,
            "lm_val_ppl": lm_ppl,
            "sft_heldout_loss": sft_loss,
        }
        print(f"[BASELINE] {name:20s} | lm_loss={lm_loss:.4f} (ppl={lm_ppl:7.2f}) | sft_loss={sft_loss:.4f}")

    payload = {"backend": backend, "vocab_size": tok.vocab_size, "checkpoints": results}
    (OUT_DIR / "baseline.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_baseline()
