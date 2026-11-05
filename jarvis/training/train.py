"""Minimal restartable training loop for a model created from scratch."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import time
try:
    import torch
    from brain.model import KainTransformer, ModelConfig, choose_device
    _TORCH_IMPORT_ERROR = None
except (ImportError, OSError, RuntimeError) as exc:
    torch = None
    KainTransformer = ModelConfig = choose_device = None
    _TORCH_IMPORT_ERROR = exc


def train(data_dir: Path, checkpoint_dir: Path, steps: int = 100, batch_size: int = 2,
          learning_rate: float = 3e-4, block_size: int = 128, width: int = 64,
          layers: int = 2, heads: int = 2, vocab_size: int = 8192, checkpoint_minutes: float = 10,
          grad_accum_steps: int = 1, warmup_steps: int = 10,
          max_hours: float | None = None) -> list[float]:
    if torch is None or _TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(f"PyTorch could not load ({type(_TORCH_IMPORT_ERROR).__name__}). Install a compatible CPU or accelerator build.")
    device = choose_device()
    train_path, val_path = data_dir / "train.bin", data_dir / "val.bin"
    train_data = torch.from_file(str(train_path), shared=False, size=train_path.stat().st_size // 2, dtype=torch.int16).to(torch.int64)
    val_data = torch.from_file(str(val_path), shared=False, size=val_path.stat().st_size // 2, dtype=torch.int16).to(torch.int64)
    if len(train_data) <= block_size or len(val_data) < 2:
        raise ValueError("Training and validation data need more tokens; rerun prepare_data.py on a larger text file.")
    config = ModelConfig(vocab_size, layers, heads, width, block_size)
    model = KainTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "latest.pt"
    start_step = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state.get("config") != config.__dict__:
            raise ValueError("Checkpoint architecture differs from this run; choose matching settings or a new checkpoint folder.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
    project_root = checkpoint_dir.parent.parent if checkpoint_dir.parent.name == "checkpoints" else checkpoint_dir.parent
    log_path = project_root / "reports" / "train_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.exists()
    losses: list[float] = []
    last_save = time.monotonic()
    training_started = last_save
    model.train()
    grad_accum_steps = max(1, grad_accum_steps)
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if not exists:
            writer.writerow(["step", "train_loss", "val_loss", "seconds"])
        for step in range(start_step, steps):
            if max_hours is not None and time.monotonic() - training_started >= max(0.0, max_hours) * 3600:
                torch.save({"step": step, "config": config.__dict__, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
                print("Training time budget reached; saved a resumable checkpoint.")
                break
            optimizer.zero_grad(set_to_none=True)
            batch_losses = []
            for _ in range(grad_accum_steps):
                indexes = torch.randint(0, len(train_data) - block_size - 1, (batch_size,))
                x = torch.stack([train_data[i:i + block_size] for i in indexes]).to(device)
                y = torch.stack([train_data[i + 1:i + block_size + 1] for i in indexes]).to(device)
                _, loss, _ = model(x, y)
                if loss is None or not torch.isfinite(loss):
                    raise FloatingPointError("Training loss became invalid; stopped before saving this step.")
                (loss / grad_accum_steps).backward()
                batch_losses.append(loss.detach())
            mean_loss = torch.stack(batch_losses).mean()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            progress = (step + 1) / max(steps, 1)
            cosine_lr = learning_rate * 0.5 * (1 + math.cos(math.pi * progress))
            warmup = min(1.0, (step + 1) / max(1, warmup_steps))
            lr = cosine_lr * warmup
            for group in optimizer.param_groups:
                group["lr"] = max(lr, learning_rate * 0.05)
            optimizer.step()
            losses.append(float(mean_loss.cpu()))
            model.eval()
            with torch.no_grad():
                vx = val_data[:min(block_size, len(val_data) - 1)].unsqueeze(0).to(device)
                vy = val_data[1:min(block_size + 1, len(val_data))].unsqueeze(0).to(device)
                _, val_loss, _ = model(vx, vy)
            model.train()
            if val_loss is None or not torch.isfinite(val_loss):
                raise FloatingPointError("Validation loss became invalid; stopped before recording this step.")
            writer.writerow([step + 1, losses[-1], float(val_loss), time.time()])
            stream.flush()
            print(f"Step {step + 1}/{steps}: training loss {losses[-1]:.4f}, validation loss {float(val_loss):.4f}")
            if (time.monotonic() - last_save) >= checkpoint_minutes * 60 or step + 1 == steps:
                torch.save({"step": step + 1, "config": config.__dict__, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
                last_save = time.monotonic()
    return losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-hours", type=float)
    args = parser.parse_args()
    try:
        train(args.data, args.checkpoints, args.steps, args.batch_size, block_size=args.block_size,
              width=args.width, layers=args.layers, heads=args.heads, vocab_size=args.vocab_size,
              grad_accum_steps=args.grad_accum_steps, max_hours=args.max_hours)
    except (ImportError, OSError, RuntimeError, ValueError, FloatingPointError) as exc:
        print(f"Training could not start: {exc}. Check requirements.txt and use the CPU mock demo while fixing setup.")
        raise SystemExit(1)

