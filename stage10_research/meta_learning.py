"""
Stage 10 — Part 4: Meta-Learning (Reptile vs Standard Init on Held-Out Tasks)
=============================================================================
Constructs 12 related symbolic/pattern rule-induction tasks:
- 8 meta-training tasks
- 4 strictly held-out meta-test tasks
Compares Reptile meta-initialization against standard SFT initialization after
K in {1, 3, 5} few-shot gradient adaptation steps on the held-out tasks.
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


def build_task_family() -> Tuple[List[List[Tuple[str, str]]], List[List[Tuple[str, str]]]]:
    """12 related rule-induction tasks (8 meta-train, 4 held-out meta-test)."""
    rules = [
        ("TAG_ALPHA", lambda w: f"[ALPHA:{w.upper()}]"),
        ("TAG_BETA", lambda w: f"[BETA:{w[::-1]}]"),
        ("TAG_GAMMA", lambda w: f"[GAMMA:{len(w)}]"),
        ("TAG_DELTA", lambda w: f"[DELTA:{w[0]}-{w[-1]}]"),
        ("WRAP_STAR", lambda w: f"*{w}*"),
        ("WRAP_HASH", lambda w: f"#{w}#"),
        ("PAIR_DOUBLE", lambda w: f"{w}+{w}"),
        ("KEY_VAL", lambda w: f"key={w};len={len(w)}"),
        # Held-out meta-test tasks:
        ("TAG_OMEGA", lambda w: f"[OMEGA:{w.upper()}]"),
        ("TAG_SIGMA", lambda w: f"[SIGMA:{w[::-1]}]"),
        ("WRAP_ARROW", lambda w: f"->{w}<-"),
        ("JSON_NODE", lambda w: f"{{\"node\":\"{w}\"}}"),
    ]
    words = ["sun", "moon", "star", "mars", "wave", "atom", "code", "tree"]
    tasks = []
    for rname, fn in rules:
        pairs = [(f"Apply rule {rname} to '{w}'.", fn(w)) for w in words]
        tasks.append(pairs)
    return tasks[:8], tasks[8:]


def encode_pair(tok: DynamicTokenizer, prompt: str, response: str, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    p_ids = tok.encode(f"User: {prompt}\nKAIN: ")
    r_ids = tok.encode(response) + [tok.eos_id]
    full = (p_ids + r_ids)[:max_len]
    x = torch.tensor([full[:-1]], dtype=torch.long)
    y = full[1:]
    for i in range(min(len(p_ids) - 1, len(y))):
        y[i] = IGNORE_INDEX
    return x, torch.tensor([y], dtype=torch.long)


@torch.no_grad()
def eval_pairs(model: BrainNetwork, tok: DynamicTokenizer, pairs: List[Tuple[str, str]], device: torch.device, max_len: int) -> float:
    model.eval()
    losses = []
    for p, r in pairs:
        x, y = encode_pair(tok, p, r, max_len)
        _, l = model(x.to(device), y.to(device))
        losses.append(float(l.item()))
    return sum(losses) / max(len(losses), 1)


def few_shot_adapt(init_state: dict, cfg: BrainConfig, tok: DynamicTokenizer, test_tasks: List[List[Tuple[str, str]]], device: torch.device, steps_list=(1, 3, 5)) -> Dict[str, float]:
    losses_by_k = {str(k): [] for k in steps_list}
    for task in test_tasks:
        support = task[:3]
        query = task[3:]
        model = BrainNetwork(cfg).to(device)
        model.load_state_dict(copy.deepcopy(init_state))
        opt = torch.optim.SGD(model.parameters(), lr=5e-3)
        for k in range(1, max(steps_list) + 1):
            model.train()
            for p, r in support:
                x, y = encode_pair(tok, p, r, cfg.block_size)
                _, l = model(x.to(device), y.to(device))
                opt.zero_grad(set_to_none=True); l.backward(); opt.step()
            if k in steps_list:
                losses_by_k[str(k)].append(eval_pairs(model, tok, query, device, cfg.block_size))
    return {k: round(sum(v) / max(len(v), 1), 4) for k, v in losses_by_k.items()}


def run_meta_learning() -> Dict[str, object]:
    device, backend = detect_best_device()
    tok = DynamicTokenizer.from_state(json.loads((DATA_DIR / "tokenizer.json").read_text(encoding="utf-8")))
    base_ckpt = torch.load(CKPT_DIR / "ckpt_sft_best.pt", map_location="cpu")
    cfg = BrainConfig.from_dict(base_ckpt["config"])
    meta_train_tasks, meta_test_tasks = build_task_family()

    # 1. Baseline: Standard SFT init few-shot adaptation on held-out tasks
    baseline_res = few_shot_adapt(base_ckpt["model"], cfg, tok, meta_test_tasks, device)
    print("[META] Baseline SFT init held-out query loss (K=1,3,5):", baseline_res)

    # 2. Reptile Meta-Training across 8 meta-train tasks
    meta_model = BrainNetwork(cfg).to(device)
    meta_model.load_state_dict(copy.deepcopy(base_ckpt["model"]))
    meta_lr = 0.25
    inner_lr = 5e-3

    for epoch in range(24):
        task = meta_train_tasks[epoch % len(meta_train_tasks)]
        fast = copy.deepcopy(meta_model)
        fast_opt = torch.optim.SGD(fast.parameters(), lr=inner_lr)
        fast.train()
        for _ in range(3):
            for p, r in task[:4]:
                x, y = encode_pair(tok, p, r, cfg.block_size)
                _, l = fast(x.to(device), y.to(device))
                fast_opt.zero_grad(set_to_none=True); l.backward(); fast_opt.step()

        with torch.no_grad():
            for mp, fp in zip(meta_model.parameters(), fast.parameters()):
                mp.data.add_(meta_lr * (fp.data - mp.data))

    reptile_state = {k: v.detach().cpu() for k, v in meta_model.state_dict().items()}
    reptile_res = few_shot_adapt(reptile_state, cfg, tok, meta_test_tasks, device)
    print("[META] Reptile Meta-init held-out query loss (K=1,3,5):", reptile_res)

    out = {"backend": backend, "baseline_sft_init": baseline_res, "reptile_meta_init": reptile_res}
    (OUT_DIR / "meta_learning.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_meta_learning()
