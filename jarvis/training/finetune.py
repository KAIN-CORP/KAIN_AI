"""Supervised fine-tuning entry point using only provided chat text."""

from pathlib import Path
import argparse
import shutil

from training.prepare_data import prepare
from training.train import train


def finetune(chat_dir: Path, data_dir: Path, checkpoints: Path, initial_checkpoint: Path,
             tokenizer_path: Path, steps: int = 50) -> list[float]:
    if not initial_checkpoint.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError("SFT needs the latest student checkpoint and its existing tokenizer.")
    checkpoints.mkdir(parents=True, exist_ok=True)
    shutil.copy2(initial_checkpoint, checkpoints / "latest.pt")
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tokenizer_path, data_dir / "tokenizer.json")
    import torch
    state = torch.load(checkpoints / "latest.pt", map_location="cpu", weights_only=False)
    config = state["config"]
    from brain.tokenizer import BPETokenizer
    tokenizer = BPETokenizer.load(data_dir / "tokenizer.json")
    if tokenizer.vocab_size > int(config["vocab_size"]):
        raise ValueError("The saved student tokenizer has more tokens than the student model supports.")
    prepare(chat_dir, data_dir, vocab_size=int(config["vocab_size"]), val_fraction=0.1)
    return train(data_dir, checkpoints, steps=int(state.get("step", 0)) + steps, batch_size=1,
                 learning_rate=1e-4, block_size=int(config["block_size"]),
                 width=int(config["n_embd"]), layers=int(config["n_layer"]),
                 heads=int(config["n_head"]), vocab_size=int(config["vocab_size"]),
                 checkpoint_minutes=10, grad_accum_steps=2, warmup_steps=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", type=Path, default=Path("data/chat"))
    parser.add_argument("--data", type=Path, default=Path("data/chat_processed"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/sft"))
    parser.add_argument("--initial-checkpoint", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"))
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    try:
        train_losses = finetune(args.chat, args.data, args.checkpoints,
                                args.initial_checkpoint, args.tokenizer, args.steps)
        print(f"SFT finished; final training loss {train_losses[-1]:.4f}.")
    except Exception as exc:
        print(f"SFT could not start ({type(exc).__name__}). Add chat text and check the model setup.")
        raise SystemExit(1)

