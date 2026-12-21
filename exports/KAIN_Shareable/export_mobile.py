"""Option B: Export KAIN's PyTorch model for standalone Android / iOS apps.

Exports TorchScript (.pt / .ptl) + tokenizer vocabulary to exports/mobile_model/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import AutonomousBrain

OUT_DIR = ROOT / "exports" / "mobile_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class _MobileForwardWrapper(torch.nn.Module):
    """Minimal forward wrapper returning logits for mobile TorchScript export."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        out = self.model(idx)
        return out[0] if isinstance(out, tuple) else out


def export_for_mobile(checkpoint: Optional[Path] = None) -> dict:
    ckpt = checkpoint or (ROOT / "kain_checkpoint.pt")
    if ckpt.exists():
        brain = AutonomousBrain.from_checkpoint(str(ckpt))
    else:
        brain = AutonomousBrain.from_preset("tiny")

    brain.model.cpu()
    brain.model.eval()
    wrapper = _MobileForwardWrapper(brain.model)
    example = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example)

    ts_path = OUT_DIR / "kain_mobile_ts.pt"
    traced.save(str(ts_path))

    lite_path = OUT_DIR / "kain_mobile.ptl"
    if hasattr(traced, "_save_for_lite_interpreter"):
        traced._save_for_lite_interpreter(str(lite_path))

    vocab_path = OUT_DIR / "tokenizer_vocab.json"
    vocab_data = {
        "vocab_size": brain.tokenizer.vocab_size if hasattr(brain.tokenizer, "vocab_size") else len(getattr(brain.tokenizer, "id_to_token", {})),
        "merges": getattr(brain.tokenizer, "merges", []),
    }
    vocab_path.write_text(json.dumps(vocab_data, indent=2), encoding="utf-8")

    guide = OUT_DIR / "MOBILE_INTEGRATION.md"
    guide.write_text(
        "# KAIN Standalone Mobile Model\n\n"
        "- **Android (PyTorch Android / Lite)**: Add `org.pytorch:pytorch_android_lite` in Gradle and load `kain_mobile.ptl`.\n"
        "- **iOS (LibTorch-Lite)**: Add `LibTorch-Lite` pod and load `kain_mobile.ptl`.\n"
        "- **Full TorchScript**: `kain_mobile_ts.pt` works with standard LibTorch.\n"
        "- **Tokenizer**: `tokenizer_vocab.json` holds the BPE merges.\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "out_dir": str(OUT_DIR),
        "ts_path": str(ts_path),
        "lite_path": str(lite_path) if lite_path.exists() else None,
        "vocab_path": str(vocab_path),
    }


if __name__ == "__main__":
    from typing import Optional
    res = export_for_mobile()
    print(json.dumps(res, indent=2))
