"""Single-step measured Colab fit check for KAIN's current Transformer."""
from __future__ import annotations

import gc
import json
import time
import torch
from network import BrainConfig, BrainNetwork

SIZES = {
    "S": dict(d_model=896, n_heads=14, n_layers=12, block_size=256),
    "M": dict(d_model=1152, n_heads=18, n_layers=20, block_size=256),
    "L": dict(d_model=1280, n_heads=20, n_layers=24, block_size=256),
    "XL": dict(d_model=1536, n_heads=24, n_layers=32, block_size=256),
}


def bench(name: str, dimensions: dict[str, int]) -> dict[str, object]:
    result: dict[str, object] = {"preset": name, "fits": False, "tokens_per_sec": None,
                                 "peak_memory_gb": None, "error": None}
    model = optimizer = scaler = None
    try:
        config = BrainConfig(vocab_size=32768, dropout=0.0, bias=True,
                             grad_checkpoint=True, fused_attention=True, **dimensions)
        config.validate()
        model = BrainNetwork(config).cuda().train()
        result["parameters"] = model.num_parameters()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        batch, width = 1, dimensions["block_size"]
        ids = torch.randint(0, config.vocab_size, (batch, width + 1), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = model(ids[:, :-1])
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, config.vocab_size), ids[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        result["fits"] = True
        result["tokens_per_sec"] = round(3 * batch * width / elapsed, 2)
        result["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        result["loss"] = float(loss.detach().cpu())
    except torch.cuda.OutOfMemoryError as exc:
        result["error"] = f"CUDA OOM: {str(exc).splitlines()[0][:180]}"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:220]}"
    finally:
        del model, optimizer, scaler
        gc.collect()
        torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    print(json.dumps({"gpu": torch.cuda.get_device_name(0),
                      "torch": torch.__version__,
                      "precision": "fp16 autocast + GradScaler; fp32 AdamW states",
                      "batch_size": 1, "steps": 3,
                      "results": [bench(name, cfg) for name, cfg in SIZES.items()]}, indent=2), flush=True)
