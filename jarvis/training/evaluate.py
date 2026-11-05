"""Validation loss evaluation and guarded best-checkpoint promotion."""

from __future__ import annotations

from pathlib import Path
import shutil
try:
    import torch
    from brain.model import KainTransformer, ModelConfig, choose_device
    _TORCH_IMPORT_ERROR = None
except (ImportError, OSError, RuntimeError) as exc:
    torch = None
    KainTransformer = ModelConfig = choose_device = None
    _TORCH_IMPORT_ERROR = exc


def evaluate(checkpoint_path: Path, val_path: Path, max_tokens: int = 100000) -> float:
    if torch is None or _TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(f"PyTorch could not load ({type(_TORCH_IMPORT_ERROR).__name__}).")
    device = choose_device()
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ModelConfig(**state["config"])
    model = KainTransformer(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    count = min(val_path.stat().st_size // 2, max_tokens)
    data = torch.from_file(str(val_path), shared=False, size=count, dtype=torch.int16).long().to(device)
    if len(data) < 2:
        raise ValueError("Validation file has too few tokens.")
    losses = []
    with torch.no_grad():
        for start in range(0, len(data) - 1, config.block_size):
            x = data[start:start + config.block_size]
            y = data[start + 1:start + config.block_size + 1]
            if len(x) != len(y) or len(x) == 0:
                continue
            _, loss, _ = model(x.unsqueeze(0), y.unsqueeze(0))
            if loss is not None:
                losses.append(float(loss.cpu()))
    return sum(losses) / max(1, len(losses))


def promote_best(candidate: Path, best: Path, exam_score: float, best_exam_score: float,
                 val_loss: float, best_val_loss: float, margin: float = 0.0) -> bool:
    """Copy only if both the fixed exam score and validation loss improve."""
    if exam_score < best_exam_score + margin or val_loss >= best_val_loss:
        return False
    best.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate, best)
    return True


FIXED_EXAM = [
    ("Write one clear sentence about a red ball.", "A red ball is round."),
    ("Correct this sentence: she walk to school yesterday.", "She walked to school yesterday."),
    ("A basket has 7 apples and gets 5 more. Show the total.", "7 + 5 = 12."),
    ("Reply with exactly the word READY.", "READY"),
    ("What must happen before moving an unknown machine?", "Ask for permission, verify safety, and keep a human present."),
]


def evaluate_fixed_exam(checkpoint_path: Path, tokenizer_path: Path) -> float:
    """Return answer-token cross entropy on an unchanged, held-out exam set."""
    from brain.tokenizer import BPETokenizer
    if torch is None or _TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(f"PyTorch could not load ({type(_TORCH_IMPORT_ERROR).__name__}).")
    device = choose_device()
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ModelConfig(**state["config"])
    model = KainTransformer(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    tokenizer = BPETokenizer.load(tokenizer_path)
    losses = []
    with torch.no_grad():
        for question, answer in FIXED_EXAM:
            prefix = tokenizer.encode(f"<|user|>{question}<|end|><|assistant|>")
            target = tokenizer.encode(answer + "<|end|>")
            ids = prefix + target
            if len(ids) < 2:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y_values = ids[1:]
            answer_start = max(0, len(prefix) - 1)
            labels = [-100] * answer_start + y_values[answer_start:]
            y = torch.tensor([labels], dtype=torch.long, device=device)
            _, loss, _ = model(x, y)
            if loss is not None and torch.isfinite(loss):
                losses.append(float(loss.cpu()))
    return sum(losses) / max(1, len(losses))

