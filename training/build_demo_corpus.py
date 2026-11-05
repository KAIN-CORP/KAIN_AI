"""Create the small, deterministic KAIN-authored CC0 CPU demo corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset_manifest import build_manifest


LICENSE = "CC0-1.0"
PROVENANCE = "Written by training/build_demo_corpus.py; deterministic arithmetic practice text authored for this repository."


def _row(index: int) -> str:
    left = (index * 7) % 97 + 1
    right = (index * 11) % 89 + 1
    total = left + right
    return (f"Arithmetic practice {index}: {left} plus {right} equals {total}. "
            "A sum is found by adding the two numbers.\n")


def build_demo_corpus(output_dir: Path) -> tuple[Path, Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train = output_dir / "train.txt"
    validation = output_dir / "validation.txt"
    sealed_test = output_dir / "test.txt"
    train.write_text("".join(_row(i) for i in range(1, 81)), encoding="utf-8")
    validation.write_text("".join(_row(i) for i in range(1001, 1021)), encoding="utf-8")
    sealed_test.write_text("".join(_row(i) for i in range(2001, 2021)), encoding="utf-8")
    manifest = build_manifest(
        [train], [validation], [sealed_test], output_dir / "manifest.json",
        seed=20261105, license_id=LICENSE, provenance=PROVENANCE,
    )
    return train, validation, sealed_test, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "demo_corpus")
    args = parser.parse_args()
    train, validation, test, manifest = build_demo_corpus(args.output)
    print(f"Created CC0 corpus files: train={train.stat().st_size} bytes, "
          f"validation={validation.stat().st_size} bytes, test={test.stat().st_size} bytes")
    print(f"Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
