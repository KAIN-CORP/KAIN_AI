"""
KAIN AI - Colab Terminal Training Script
Run directly in Google Colab's Terminal (or a Colab !python cell) on a T4/A100 GPU:
    python colab_terminal_train.py --epochs 28 --batch-size 32 --lr 2e-4
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch

# Allow running either from exports/colab_bundle or from repo root
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent if (HERE.parent.parent / "network.py").exists() else HERE
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kain_instruct_trainer import KainInstructTrainer


def resolve_path(arg_path: str, fallbacks: list[Path]) -> str:
    p = Path(arg_path)
    if p.exists():
        return str(p)
    for fb in fallbacks:
        if fb.exists():
            return str(fb)
    return str(p)


def main():
    parser = argparse.ArgumentParser(description="Train KAIN 100M in Colab Terminal")
    parser.add_argument("--model", default="100m", help="Model tier: 100m, 1b, etc.")
    parser.add_argument("--epochs", type=int, default=28, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (32 works well on Colab T4 16GB)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--max-seq-len", type=int, default=256, help="Max sequence length")
    parser.add_argument(
        "--corpus",
        default="kain_perfect_conv_corpus.json",
        help="Path to JSON corpus",
    )
    args = parser.parse_args()

    corpus_path = resolve_path(
        args.corpus,
        [
            HERE / "kain_perfect_conv_corpus.json",
            REPO_ROOT / "data" / "kain_perfect_conv_corpus.json",
            REPO_ROOT / "data" / "kain_master_corpus.json",
        ],
    )
    if not Path(corpus_path).exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    print("=== KAIN Colab Terminal Trainer ===")
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        print(f"XPU detected: {torch.xpu.get_device_name(0)}")
    else:
        print("No GPU detected — running on CPU (slower). In Colab, switch Runtime -> T4 GPU.")

    print(f"Repo root : {REPO_ROOT}")
    print(f"Corpus    : {corpus_path}")
    print(f"Config    : model={args.model}, epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}")

    t0 = time.time()
    os.chdir(REPO_ROOT)
    trainer = KainInstructTrainer(
        model_target=args.model,
        data_file=corpus_path,
        max_seq_len=args.max_seq_len,
        auto_resume=True,
    )
    trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    elapsed = time.time() - t0
    print(f"\nTraining finished in {elapsed:.1f}s! Checkpoint updated: {trainer.ckpt_path}")

    # Quick basic conversation check
    print("\n=== Quick Basic Conversation Check ===")
    trainer.test_generation([
        "hi",
        "who created you?",
        "how are you?",
        "thank you",
        "bye",
    ])


if __name__ == "__main__":
    main()
