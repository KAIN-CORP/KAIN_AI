"""Unit checks for real-run log, chart, and fixed-seed sample artifacts."""

from __future__ import annotations

import csv

from train import _append_training_row, _draw_loss_chart, _write_samples


def test_training_log_chart_and_twenty_samples_are_created(tmp_path) -> None:
    log_path = tmp_path / "reports" / "train_log.csv"
    run_id = "test-run"
    base = {"run_id": run_id, "phase": "before", "step": 0, "train_loss": 2.0,
            "val_loss": 2.5, "tokens_per_sec": 0.0, "parameters": 123, "elapsed_seconds": 0.0}
    _append_training_row(log_path, base)
    after = dict(base, phase="pass_1", step=10, train_loss=1.0, val_loss=1.5)
    _append_training_row(log_path, after)
    plot_path = tmp_path / "loss.png"
    _draw_loss_chart(log_path, plot_path, run_id)
    assert plot_path.is_file() and plot_path.stat().st_size > 0
    with log_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[-1]["train_loss"]) < float(rows[0]["train_loss"])
    assert float(rows[-1]["val_loss"]) < float(rows[0]["val_loss"])

    class StubBrain:
        def generate(self, prompt, **kwargs):
            return f" continuation for {prompt}"

    samples = tmp_path / "samples.md"
    _write_samples(StubBrain(), samples, count=20, seed=123)
    lines = [line for line in samples.read_text(encoding="utf-8").splitlines() if line[:1].isdigit()]
    assert len(lines) == 20
