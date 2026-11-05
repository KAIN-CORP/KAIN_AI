"""Check that splitting training at a checkpoint does not change CPU losses."""

from pathlib import Path
import tempfile

import torch

from core import AutonomousBrain
from memory import TrainConfig
from network import BrainConfig
from tokenizer import DynamicTokenizer


TRAINING_TEXT = "The small student learns this fixed lesson. " * 12


def _new_brain() -> AutonomousBrain:
    config = TrainConfig(
        batch_size=4,
        grad_accum_steps=1,
        replay_fraction=0.25,
        replay_capacity=64,
        stride=8,
        learning_rate=0.001,
        min_learning_rate=0.0001,
        warmup_steps=0,
        cycle_steps=10_000,
        cycle_mult=1.0,
        surprise_threshold=10.0,
        restart_cooldown=10_000,
        max_steps_per_feed=1,
        log_every=0,
    )
    model = BrainConfig(
        vocab_size=259,
        d_model=16,
        n_heads=4,
        n_layers=1,
        block_size=16,
        dropout=0.1,
        fused_attention=False,
    )
    tokenizer = DynamicTokenizer(learn_merges=False, add_new_chars=False)
    return AutonomousBrain(model, config, tokenizer, device="cpu", seed=777)


def _train(brain: AutonomousBrain, count: int) -> list[float]:
    losses: list[float] = []
    for _ in range(count):
        report = brain.feed_text(TRAINING_TEXT, domain="resume-proof")
        assert report.steps == 1
        losses.extend(report.losses)
    return losses


def test_twenty_steps_match_ten_steps_plus_checkpoint_resume_plus_ten() -> None:
    torch.set_num_threads(1)
    uninterrupted = _new_brain()
    expected = _train(uninterrupted, 20)

    split = _new_brain()
    first = _train(split, 10)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "resume.pt"
        split.save_checkpoint(str(checkpoint))
        resumed = AutonomousBrain.from_checkpoint(str(checkpoint), device="cpu")
        second = _train(resumed, 10)

    assert first + second == expected
