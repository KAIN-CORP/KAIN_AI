from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from core import AutonomousBrain
from network import BrainConfig, BrainNetwork, OnticMonad


class OnticMonadTests(unittest.TestCase):
    def test_novelty_memory_expands_once_then_respects_cap(self) -> None:
        monad = OnticMonad(hidden_size=8, friction_threshold=0.01, max_structures=2)
        monad.train()
        first = torch.ones(2, 4, 8)
        output, friction = monad(first)
        self.assertEqual(output.shape, first.shape)
        self.assertTrue(math.isfinite(float(friction)))
        self.assertEqual(monad.structural_tensor.shape, (1, 8))
        self.assertTrue(monad.commit_pending_structure())
        self.assertEqual(monad.structural_tensor.shape, (2, 8))

        monad(first)
        self.assertFalse(monad.commit_pending_structure())
        monad(torch.full_like(first, 3.0))
        self.assertFalse(monad.commit_pending_structure())
        self.assertEqual(monad.structural_tensor.shape, (2, 8))

        monad.eval()
        monad(torch.full_like(first, -3.0))
        self.assertEqual(monad.structural_tensor.shape, (2, 8))

    def test_expanded_structure_round_trips_in_state_dict(self) -> None:
        monad = OnticMonad(hidden_size=8, friction_threshold=0.01, max_structures=3)
        monad.train()
        monad(torch.ones(2, 4, 8))
        restored = OnticMonad(hidden_size=8, friction_threshold=0.01, max_structures=3)
        restored.load_state_dict(monad.state_dict())
        self.assertTrue(torch.equal(restored.structural_tensor, monad.structural_tensor))
        self.assertTrue(torch.equal(restored.phase_vector, monad.phase_vector))

    def test_optional_network_reports_cost_and_backpropagates(self) -> None:
        cfg = BrainConfig(vocab_size=32, d_model=16, n_heads=4, n_layers=2,
                          block_size=8, dropout=0.0, ontic_monad=True,
                          ontic_friction_threshold=0.001, ontic_max_structures=3)
        model = BrainNetwork(cfg)
        model.train()
        tokens = torch.randint(0, cfg.vocab_size, (2, 6))
        logits, loss = model(tokens, tokens)
        self.assertEqual(logits.shape, (2, 6, cfg.vocab_size))
        assert loss is not None
        loss.backward()
        self.assertIsNotNone(model.last_metabolic_cost)
        self.assertTrue(math.isfinite(float(model.last_metabolic_cost)))
        self.assertEqual(model.commit_ontic_growth(), 2)
        self.assertTrue(any(block.ontic.structural_tensor.shape[0] > 1 for block in model.blocks))

    def test_growth_commits_after_checkpointed_backward(self) -> None:
        cfg = BrainConfig(vocab_size=32, d_model=16, n_heads=4, n_layers=1,
                          block_size=8, dropout=0.0, grad_checkpoint=True,
                          ontic_monad=True, ontic_friction_threshold=0.001,
                          ontic_max_structures=3)
        model = BrainNetwork(cfg).train()
        tokens = torch.randint(0, cfg.vocab_size, (2, 6))
        _, loss = model(tokens, tokens)
        assert loss is not None
        loss.backward()
        before = model.blocks[0].ontic.structural_tensor.shape[0]
        self.assertEqual(before, 1)
        self.assertEqual(model.commit_ontic_growth(), 1)
        self.assertEqual(model.blocks[0].ontic.structural_tensor.shape[0], 2)

    def test_legacy_checkpoint_can_enable_and_save_parameter_free_monads(self) -> None:
        brain = AutonomousBrain.from_preset("tiny", device="cpu", seed=7)
        original_parameter_count = brain.model.num_parameters()
        brain.enable_ontic_monads()
        self.assertEqual(brain.model.num_parameters(), original_parameter_count)
        report = brain.feed_text("User: A->B; B->C; Q:A->\nKAIN: B\n" * 8, epochs=1)
        self.assertGreater(report.steps, 0)
        self.assertIsNotNone(report.mean_metabolic_cost)
        assert report.mean_metabolic_cost is not None
        self.assertGreaterEqual(report.mean_metabolic_cost, 0.0)
        metrics = brain.evaluate_metrics("User: A->B; B->C; Q:A->\nKAIN: B\n")
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertIsNotNone(metrics["metabolic_cost"])
        assert metrics["metabolic_cost"] is not None
        self.assertTrue(math.isfinite(metrics["metabolic_cost"]))

        with tempfile.TemporaryDirectory(prefix="kain-ontic-test-") as tmp:
            checkpoint = Path(tmp) / "ontic.pt"
            brain.save_checkpoint(str(checkpoint))
            loaded = AutonomousBrain.from_checkpoint(str(checkpoint), device="cpu")
        self.assertTrue(loaded.model.config.ontic_monad)
        self.assertTrue(torch.equal(
            loaded.model.blocks[0].ontic.structural_tensor,
            brain.model.blocks[0].ontic.structural_tensor,
        ))
        self.assertEqual(loaded.global_step, brain.global_step)


if __name__ == "__main__":
    unittest.main()
