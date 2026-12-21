"""
Stage 3: Foundation Model Pretraining (From Untrained Initialization)
====================================================================
Trains a brand-new, randomly initialized BrainNetwork (Decoder-only Transformer)
using next-token prediction on packed multi-domain tokens.
- Saves untrained_init.pt before step 1 for baseline comparison.
- Supports automatic resume from ckpt_pretrain_latest.pt.
- Tracks train loss, held-out val loss, perplexity, throughput, grad norm, and memory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import psutil
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from network import BrainConfig, BrainNetwork
from state_manager import detect_best_device
from tokenizer import DynamicTokenizer

FP_DIR = Path(__file__).resolve().parent
DATA_DIR = FP_DIR / "data"
CKPT_DIR = FP_DIR / "checkpoints"
LOG_DIR = FP_DIR / "logs"
for d in (CKPT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def evaluate_split(model: BrainNetwork, tokens: torch.Tensor, block_size: int, batch_size: int, device: torch.device, max_batches: int = 32) -> float:
    model.eval()
    n = len(tokens) - block_size - 1
    if n <= 0:
        return float("nan")
    losses = []
    step = max(1, n // max_batches)
    for i in range(0, min(n, step * max_batches), step * batch_size):
        xs, ys = [], []
        for b in range(batch_size):
            pos = (i + b * step) % n
            xs.append(tokens[pos : pos + block_size])
            ys.append(tokens[pos + 1 : pos + 1 + block_size])
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
        if len(losses) >= max_batches:
            break
    model.train()
    return sum(losses) / max(len(losses), 1)


def get_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def pretrain(preset: str = "small", total_steps: int = 1200, batch_size: int = 16, max_lr: float = 5e-4, eval_every: int = 100) -> Dict[str, object]:
    device, backend_desc = detect_best_device()
    tok_state = json.loads((DATA_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    tok = DynamicTokenizer.from_state(tok_state)
    train_tokens = torch.load(DATA_DIR / "train_tokens.pt", map_location="cpu")
    val_tokens = torch.load(DATA_DIR / "val_tokens.pt", map_location="cpu")

    cfg = BrainConfig.preset(preset, vocab_size=tok.vocab_size)
    model = BrainNetwork(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)

    untrained_path = CKPT_DIR / "untrained_init.pt"
    latest_path = CKPT_DIR / "ckpt_pretrain_latest.pt"
    best_path = CKPT_DIR / "ckpt_pretrain_best.pt"
    csv_path = LOG_DIR / "pretrain_metrics.csv"

    start_step = 0
    best_val = float("inf")

    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[RESUME] Resumed pretraining from step {start_step}, best_val={best_val:.4f}")
    else:
        torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "step": 0}, untrained_path)
        init_val = evaluate_split(model, val_tokens, cfg.block_size, batch_size, device)
        print(f"[INIT] Saved untrained_init.pt | params={model.num_parameters():,} | init_val_loss={init_val:.4f} (ln(V)={math.log(tok.vocab_size):.4f})")

    n_train = len(train_tokens) - cfg.block_size - 1
    warmup = max(20, total_steps // 12)
    t0 = time.time()
    last_eval_t = t0

    model.train()
    for step in range(start_step + 1, total_steps + 1):
        lr = get_lr(step, total_steps, max_lr, max_lr * 0.1, warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        starts = torch.randint(0, n_train, (batch_size,))
        x = torch.stack([train_tokens[s : s + cfg.block_size] for s in starts]).to(device)
        y = torch.stack([train_tokens[s + 1 : s + 1 + cfg.block_size] for s in starts]).to(device)

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        if step % eval_every == 0 or step == total_steps:
            val_loss = evaluate_split(model, val_tokens, cfg.block_size, batch_size, device)
            ppl = math.exp(min(val_loss, 20.0))
            dt = max(time.time() - last_eval_t, 1e-6)
            toks_sec = (eval_every * batch_size * cfg.block_size) / dt
            last_eval_t = time.time()
            ram_gb = psutil.virtual_memory().used / (1024 ** 3)

            row = {
                "step": step,
                "train_loss": round(float(loss.item()), 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(ppl, 2),
                "grad_norm": round(grad_norm, 3),
                "lr": f"{lr:.2e}",
                "tok_per_sec": round(toks_sec, 1),
                "ram_used_gb": round(ram_gb, 2),
                "elapsed_sec": round(time.time() - t0, 1),
            }
            new_file = not csv_path.exists()
            with csv_path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new_file:
                    w.writeheader()
                w.writerow(row)

            print(f"Step {step:4d}/{total_steps} | train={row['train_loss']:.4f} | val={val_loss:.4f} (ppl={ppl:.1f}) | grad={grad_norm:.2f} | {toks_sec:,.0f} tok/s")

            ckpt_payload = {
                "config": cfg.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "best_val_loss": min(best_val, val_loss),
            }
            torch.save(ckpt_payload, latest_path)
            if val_loss < best_val:
                best_val = val_loss
                torch.save(ckpt_payload, best_path)

    return {"backend": backend_desc, "params": model.num_parameters(), "steps": total_steps, "best_val_loss": round(best_val, 4), "best_ppl": round(math.exp(min(best_val, 20.0)), 2)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="small")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--eval-every", type=int, default=100)
    args = p.parse_args()
    res = pretrain(args.preset, args.steps, args.batch_size, args.lr, args.eval_every)
    print("PRETRAIN COMPLETE:", json.dumps(res))
