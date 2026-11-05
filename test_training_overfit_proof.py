"""Regression test for the measurable CPU overfit proof."""

from training.overfit_proof import run_overfit


def test_tiny_random_init_model_reduces_loss_by_at_least_half_on_cpu() -> None:
    result = run_overfit(steps=120)
    assert result.final_loss <= result.initial_loss * 0.5
    assert result.elapsed_seconds < 300
    assert result.parameter_count > 0
