"""Run one bounded KAIN S-scale training pass inside an existing Colab VM.

This file is executed by ``colab exec -f``. The project bundle must first be
uploaded to /content/kain_training_bundle.zip. The demo corpus is CC0 and the
sealed test file is deliberately never passed to the trainer.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import zipfile


BUNDLE = Path("/content/kain_training_bundle.zip")
ROOT = Path("/content/kain_training")


def main() -> int:
    if not BUNDLE.is_file():
        raise FileNotFoundError(f"training bundle not found: {BUNDLE}")
    import torch

    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required; refusing to run this GPU job on CPU.")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE) as archive:
        archive.extractall(ROOT)

    # Install only missing runtime dependencies. Keep Colab's CUDA PyTorch.
    requirements = ["numpy", "Pillow", "python-dotenv"]
    import importlib.util

    missing = [package for package, module in (("numpy", "numpy"), ("Pillow", "PIL"),
                                                ("python-dotenv", "dotenv"))
               if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)

    project = ROOT
    train = project / "train.py"
    manifest = project / "data" / "demo_corpus" / "manifest.json"
    if not train.is_file() or not manifest.is_file():
        raise RuntimeError("bundle is missing train.py or the CC0 demo manifest")

    command = [sys.executable, str(train), "--manifest", str(manifest),
               "--preset", "S", "--checkpoint", str(project / "checkpoints" / "colab_S.pt"),
               "--passes", "1", "--device", "cuda", "--chunk-chars", "4096",
               "--save-every", "1", "--run-log", str(project / "reports" / "colab_train_log.csv"),
               "--loss-plot", str(project / "reports" / "colab_loss.png"),
               "--samples-output", str(project / "reports" / "colab_samples.md"),
               "--sample-count", "2", "--sample-seed", "20261210"]
    print("Starting one CC0 demo training pass on the Colab GPU.", flush=True)
    result = subprocess.run(command, cwd=project, check=False)
    if result.returncode != 0:
        return result.returncode

    output = project / "colab_output.zip"
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in ("checkpoints/colab_S.pt", "reports/colab_train_log.csv",
                         "reports/colab_loss.png", "reports/colab_samples.md"):
            item = project / relative
            if item.is_file():
                archive.write(item, relative)
    print(f"Training output bundle: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
