"""Measure a real CPU loss drop on a tiny from-scratch Transformer task."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import torch

from network import BrainConfig, BrainNetwork


@dataclass(frozen=True)
class OverfitResult:
    initial_loss: float
    final_loss: float
    loss_ratio: float
    steps: int
    elapsed_seconds: float
    parameter_count: int


def run_overfit(steps: int = 120, seed: int = 123) -> OverfitResult:
    """Train a small random-init model on one repeated sequence and measure loss."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = BrainConfig(
        vocab_size=16,
        d_model=32,
        n_heads=4,
        n_layers=2,
        block_size=16,
        dropout=0.0,
        fused_attention=False,
    )
    model = BrainNetwork(config).cpu()
    sequence = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8]] * 8,
        dtype=torch.long,
    )
    inputs, targets = sequence[:, :-1], sequence[:, 1:]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
    with torch.no_grad():
        initial = float(model(inputs, targets)[1])
    started = time.perf_counter()
    final = initial
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        if loss is None or not torch.isfinite(loss):
            raise FloatingPointError("CPU overfit proof produced a non-finite loss")
        loss.backward()
        optimizer.step()
        final = float(loss.detach())
        if time.perf_counter() - started >= 290:
            raise TimeoutError("CPU overfit proof exceeded the five-minute limit")
    elapsed = time.perf_counter() - started
    return OverfitResult(initial, final, final / initial, steps, elapsed, model.num_parameters())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--json", type=Path, help="optional path for the measured result")
    args = parser.parse_args()
    result = run_overfit(args.steps)
    print(json.dumps(asdict(result), sort_keys=True))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    if result.loss_ratio > 0.5:
        raise SystemExit("CPU overfit proof failed: loss did not fall by at least 50%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
