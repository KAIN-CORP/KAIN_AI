"""
Stage 4: Supervised Fine-Tuning (SFT)
=====================================
Loads ckpt_pretrain_best.pt (preserving it untouched) and fine-tunes with
Target-Loss Masking (IGNORE_INDEX = -100 on prompt tokens) across:
- Question answering & explanation
- Instruction following & summarization
- Mathematical problem solving & Python programming
- Reasoning & structured JSON output
Evaluates held-out SFT validation loss before and after fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from network import BrainConfig, BrainNetwork, IGNORE_INDEX
from state_manager import detect_best_device
from tokenizer import DynamicTokenizer, PAD_ID

FP_DIR = Path(__file__).resolve().parent
DATA_DIR = FP_DIR / "data"
CKPT_DIR = FP_DIR / "checkpoints"


EXTRA_SFT_EXAMPLES: List[Dict[str, str]] = [
    # Summarization
    {
        "prompt": "Summarize in one sentence: Transformers use self-attention to weigh relationships between all tokens in a sequence in parallel, replacing sequential recurrence.",
        "response": "Transformers replace sequential recurrence with parallel self-attention so every token can directly attend to every other token."
    },
    {
        "prompt": "Summarize: Deduplication, quality filtering, and train/validation splitting prevent data leakage and memorization of noisy web scrapes.",
        "response": "Clean data pipelines—deduplication, filtering, and strict train/validation splits—improve generalization and prevent evaluation leakage."
    },
    # Structured JSON output
    {
        "prompt": "Return a JSON object with keys 'name', 'language', and 'local' for KAIN.",
        "response": "{\"name\": \"KAIN\", \"language\": \"Python\", \"local\": true}"
    },
    {
        "prompt": "Return a JSON array of 3 prime numbers greater than 10.",
        "response": "[11, 13, 17]"
    },
    # Uncertainty & Honesty
    {
        "prompt": "What is the exact stock price of Acme Corp tomorrow?",
        "response": "I cannot know tomorrow's stock price because future market prices are uncertain and cannot be observed in advance."
    },
    {
        "prompt": "Are you a conscious human being?",
        "response": "No. I am a mathematical neural network running on computer hardware, not a conscious human being."
    },
]


def build_sft_samples(tok: DynamicTokenizer, max_len: int = 256) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]]]:
    items: List[Dict[str, str]] = []
    master = ROOT / "data" / "kain_master_corpus.json"
    if master.exists():
        items.extend(json.loads(master.read_text(encoding="utf-8")))
    items.extend(EXTRA_SFT_EXAMPLES)

    rng = random.Random(42)
    rng.shuffle(items)

    samples: List[Tuple[List[int], List[int]]] = []
    for it in items:
        p_ids = tok.encode(f"User: {it['prompt'].strip()}\nKAIN: ")
        r_ids = tok.encode(it["response"].strip()) + [tok.eos_id]
        full = (p_ids + r_ids)[:max_len]
        if len(full) < 4:
            continue
        x = full[:-1]
        y = full[1:]
        mask_len = min(len(p_ids) - 1, len(y))
        for i in range(mask_len):
            y[i] = IGNORE_INDEX
        samples.append((x, y))

    split = max(1, int(len(samples) * 0.9))
    return samples[:split], samples[split:]


def make_batches(samples: List[Tuple[List[int], List[int]]], batch_size: int, shuffle: bool = True):
    idxs = list(range(len(samples)))
    if shuffle:
        random.shuffle(idxs)
    for i in range(0, len(idxs), batch_size):
        chunk = [samples[j] for j in idxs[i : i + batch_size]]
        m = max(len(s[0]) for s in chunk)
        xs = [s[0] + [PAD_ID] * (m - len(s[0])) for s in chunk]
        ys = [s[1] + [IGNORE_INDEX] * (m - len(s[1])) for s in chunk]
        yield torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def eval_sft(model: BrainNetwork, val_samples: List[Tuple[List[int], List[int]]], device: torch.device, batch_size: int = 16) -> float:
    model.eval()
    losses = []
    for x, y in make_batches(val_samples, batch_size, shuffle=False):
        _, loss = model(x.to(device), y.to(device))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def run_sft(epochs: int = 18, batch_size: int = 16, lr: float = 3e-4) -> Dict[str, object]:
    device, backend_desc = detect_best_device()
    tok = DynamicTokenizer.from_state(json.loads((DATA_DIR / "tokenizer.json").read_text(encoding="utf-8")))
    pre_ckpt = torch.load(CKPT_DIR / "ckpt_pretrain_best.pt", map_location="cpu")
    cfg = BrainConfig.from_dict(pre_ckpt["config"])

    model = BrainNetwork(cfg).to(device)
    model.load_state_dict(pre_ckpt["model"])

    train_samples, val_samples = build_sft_samples(tok, max_len=cfg.block_size)
    before_val = eval_sft(model, val_samples, device, batch_size)
    print(f"[SFT] Device={backend_desc} | train={len(train_samples)} | val={len(val_samples)} | before_val_loss={before_val:.4f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * max(1, len(train_samples) // batch_size + 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    best_val = before_val
    best_path = CKPT_DIR / "ckpt_sft_best.pt"
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for x, y in make_batches(train_samples, batch_size, shuffle=True):
            _, loss = model(x.to(device), y.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_losses.append(float(loss.item()))
        tr_loss = sum(tr_losses) / max(len(tr_losses), 1)
        val_loss = eval_sft(model, val_samples, device, batch_size)
        print(f"Epoch {epoch:2d}/{epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | elapsed={time.time()-t0:.1f}s")
        if val_loss <= best_val:
            best_val = val_loss
            torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, best_path)

    return {"before_val_loss": round(before_val, 4), "after_val_loss": round(best_val, 4), "sft_checkpoint": str(best_path)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args()
    print("SFT COMPLETE:", json.dumps(run_sft(args.epochs, args.batch_size, args.lr)))
