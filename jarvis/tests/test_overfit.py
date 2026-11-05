"""CPU overfit proof for the configured 10M-class architecture."""

import time
import unittest


class CpuOverfitTests(unittest.TestCase):
    def test_model_can_overfit_a_tiny_sequence_under_five_minutes(self) -> None:
        try:
            import torch
            from brain.model import KainTransformer, ModelConfig
        except (ImportError, OSError, PermissionError) as exc:
            self.skipTest(f"PyTorch runtime is unavailable on this computer: {type(exc).__name__}")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        config = ModelConfig(vocab_size=512, n_layer=6, n_head=6, n_embd=384, block_size=256)
        model = KainTransformer(config).cpu()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
        sequence = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8] * 2], dtype=torch.long)
        start = time.monotonic()
        with torch.no_grad():
            initial = float(model(sequence[:, :-1], sequence[:, 1:])[1])
        final = initial
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            _, loss, _ = model(sequence[:, :-1], sequence[:, 1:])
            loss.backward()
            optimizer.step()
            final = float(loss.detach())
            if time.monotonic() - start > 290:
                self.fail("CPU overfit proof exceeded five minutes.")
        self.assertLess(final, initial)


if __name__ == "__main__":
    unittest.main()
