"""Tokenize local text files into train.bin and val.bin."""

from pathlib import Path
import argparse
import shutil
import numpy as np

from brain.tokenizer import BPETokenizer


def prepare(input_dir: Path, output_dir: Path, vocab_size: int = 512, val_fraction: float = 0.05) -> None:
    texts = [p.read_text(encoding="utf-8", errors="replace") for p in sorted(input_dir.glob("*.txt"))]
    combined = "\n\n".join(texts)
    if len(combined) < 2:
        raise ValueError(f"Add at least one non-empty .txt file in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer = BPETokenizer.load(tokenizer_path) if tokenizer_path.exists() else BPETokenizer.train(combined, vocab_size)
    ids = np.asarray(tokenizer.encode(combined), dtype=np.uint16)
    split = max(1, min(len(ids) - 1, int(len(ids) * (1 - val_fraction))))
    ids[:split].tofile(output_dir / "train.bin")
    ids[split:].tofile(output_dir / "val.bin")
    fixed_validation = output_dir / "fixed_val.bin"
    if not fixed_validation.exists():
        shutil.copy2(output_dir / "val.bin", fixed_validation)
    tokenizer.save(tokenizer_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    prepare(args.input, args.output, args.vocab_size)
    print(f"Prepared data in {args.output}.")

