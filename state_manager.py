"""
KAIN Save-Game & Hardware Detection Helper
==========================================
1. Detects fastest compute backend (PyTorch XPU -> OpenVINO -> CUDA -> CPU).
2. Maintains KAIN_STATE/latest_checkpoint.json so training & teacher loops
   can automatically resume from the latest checkpoint without repeating work.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch

ROOT = Path(__file__).parent
STATE_DIR = ROOT / "KAIN_STATE"
STATE_DIR.mkdir(parents=True, exist_ok=True)
LATEST_PTR = STATE_DIR / "latest_checkpoint.json"


def detect_best_device() -> tuple[torch.device, str]:
    """Detect fastest available backend: PyTorch XPU -> OpenVINO -> CUDA -> CPU."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        name = torch.xpu.get_device_name(0)
        return torch.device("xpu"), f"PyTorch XPU ({name})"
    try:
        import openvino  # noqa: F401
        return torch.device("cpu"), f"OpenVINO {openvino.__version__} (CPU/NPU)"
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda"), f"PyTorch CUDA ({torch.cuda.get_device_name(0)})"
    return torch.device("cpu"), "CPU"


def save_latest_pointer(
    ckpt_path: str | Path,
    tier: str,
    epoch: int = 0,
    loss: float = 0.0,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically update KAIN_STATE/latest_checkpoint.json."""
    payload: Dict[str, Any] = {
        "latest_checkpoint": str(Path(ckpt_path).resolve()),
        "tier": tier,
        "epoch": epoch,
        "loss": round(float(loss), 6),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        payload.update(extra)
    tmp = LATEST_PTR.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(LATEST_PTR)


def load_latest_pointer(default_ckpt: Optional[str | Path] = None) -> Dict[str, Any]:
    """Read KAIN_STATE/latest_checkpoint.json if it exists and points to a real file."""
    if LATEST_PTR.exists():
        try:
            data = json.loads(LATEST_PTR.read_text(encoding="utf-8"))
            ckpt = Path(data.get("latest_checkpoint", ""))
            if ckpt.exists():
                return data
        except Exception:
            pass
    return {
        "latest_checkpoint": str(default_ckpt) if default_ckpt else "",
        "tier": "100m",
        "epoch": 0,
        "loss": 0.0,
    }
