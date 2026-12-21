"""
Stage 10 — Part 3: Active Learning (Uncertainty Acquisition vs Random Sampling)
=============================================================================
Measures whether uncertainty-based active sample selection (ranking pool
examples by predictive NLL / entropy) improves sample efficiency on a held-out
test set compared to uniform random sampling at equal sample budgets.
"""

from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from network import BrainConfig, BrainNetwork, IGNORE_INDEX
from state_manager import detect_best_device
from tokenizer import DynamicTokenizer

FP_DIR = ROOT / "foundation_programme"
DATA_DIR = FP_DIR / "data"
CKPT_DIR = FP_DIR / "checkpoints"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def encode_pair(tok: DynamicTokenizer, prompt: str, response: str, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    p_ids = tok.encode(f"User: {prompt.strip()}\nKAIN: ")
    r_ids = tok.encode(response.strip()) + [tok.eos_id]
    full = (p_ids + r_ids)[:max_len]
    x = torch.tensor([full[:-1]], dtype=torch.long)
    y = full[1:]
    for i in range(min(len(p_ids) - 1, len(y))):
        y[i] = IGNORE_INDEX
    return x, torch.tensor([y], dtype=torch.long)


@torch.no_grad()
def score_uncertainty(model: BrainNetwork, tok: DynamicTokenizer, items: List[Dict[str, str]], device: torch.device, max_len: int) -> List[Tuple[int, float]]:
    model.eval()
    scores = []
    for idx, it in enumerate(items):
        x, y = encode_pair(tok, it["prompt"], it["response"], max_len)
        _, loss = model(x.to(device), y.to(device))
        scores.append((idx, float(loss.item())))
    return scores


@torch.no_grad()
def eval_pool(model: BrainNetwork, tok: DynamicTokenizer, items: List[Dict[str, str]], device: torch.device, max_len: int) -> float:
    model.eval()
    losses = []
    for it in items:
        x, y = encode_pair(tok, it["prompt"], it["response"], max_len)
        _, loss = model(x.to(device), y.to(device))
        losses.append(float(loss.item()))
    return round(sum(losses) / max(len(losses), 1), 4)


def run_active_learning() -> Dict[str, object]:
    device, backend = detect_best_device()
    tok = DynamicTokenizer.from_state(json.loads((DATA_DIR / "tokenizer.json").read_text(encoding="utf-8")))
    base_ckpt = torch.load(CKPT_DIR / "ckpt_pretrain_best.pt", map_location="cpu")
    cfg = BrainConfig.from_dict(base_ckpt["config"])

    master = json.loads((ROOT / "data" / "kain_master_corpus.json").read_text(encoding="utf-8"))
    rng = random.Random(123)
    shuffled = list(master)
    rng.shuffle(shuffled)
    pool = shuffled[:240]
    heldout = shuffled[240:300]

    budgets = [20, 40, 60]
    results = {"random_sampling": {}, "active_uncertainty": {}}

    for method in ("random_sampling", "active_uncertainty"):
        for b in budgets:
            model = BrainNetwork(cfg).to(device)
            model.load_state_dict(copy.deepcopy(base_ckpt["model"]))
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

            if method == "random_sampling":
                chosen = rng.sample(pool, b)
            else:
                scored = score_uncertainty(model, tok, pool, device, cfg.block_size)
                top_idxs = [i for i, _ in sorted(scored, key=lambda z: z[1], reverse=True)[:b]]
                chosen = [pool[i] for i in top_idxs]

            model.train()
            for _ in range(8):
                for it in chosen:
                    x, y = encode_pair(tok, it["prompt"], it["response"], cfg.block_size)
                    _, loss = model(x.to(device), y.to(device))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            val_loss = eval_pool(model, tok, heldout, device, cfg.block_size)
            results[method][str(b)] = val_loss
            print(f"[ACTIVE] {method:18s} | budget={b:2d} | heldout_loss={val_loss:.4f}")

    out = {"backend": backend, "pool_size": len(pool), "heldout_size": len(heldout), "results": results}
    (OUT_DIR / "active_learning.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_active_learning()
