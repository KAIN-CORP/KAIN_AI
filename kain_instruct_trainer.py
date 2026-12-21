"""
KAIN Claude-Style Target-Masked Instruction Engine
=================================================
Implements modern Instruction Supervised Fine-Tuning (SFT):
1. Target-Loss Masking: Zero loss on user prompts (IGNORE_INDEX = -100).
2. All-Masked Target & Non-Finite Guards: Prevents NaN loss or gradient spikes.
3. Grouped Internal Validation Split: Prevents paraphrase leakage across train/val.
4. Hardware Accelerated: Intel Arc XPU bf16 autocast, weight decay, and early stopping.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

ROOT_DIR = Path(__file__).resolve().parent
VENV_LIB_BIN = ROOT_DIR / "venv" / "Library" / "bin"
VENV_SCRIPTS = ROOT_DIR / "venv" / "Scripts"
for _p in (VENV_SCRIPTS, VENV_LIB_BIN):
    if _p.exists():
        os.environ["PATH"] = str(_p) + os.pathsep + os.environ.get("PATH", "")
if VENV_LIB_BIN.exists() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(VENV_LIB_BIN))

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F

from core import AutonomousBrain
from network import BrainConfig, BrainNetwork, IGNORE_INDEX
from tokenizer import DynamicTokenizer, BOS_ID, EOS_ID, PAD_ID
from state_manager import detect_best_device, save_latest_pointer, load_latest_pointer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("kain_instruct")

DATA_FILE = ROOT_DIR / "data" / "kain_instruct_corpus.json"
CHECKPOINT_5M = ROOT_DIR / "kain_instruct_checkpoint.pt"
CHECKPOINT_100M = ROOT_DIR / "kain_100m_checkpoint.pt"

_GROUP_STOPWORDS = {
    "what", "is", "the", "are", "in", "a", "an", "of", "do", "does",
    "how", "many", "which", "who", "for", "to", "there", "make", "one",
    "and", "or", "on", "at", "by", "from", "that", "this", "be", "can",
    "you", "tell", "me", "your", "name", "explain", "simply", "calculate",
}


def canonical_topic_signature(prompt: str) -> str:
    """Group key based on canonical stopword-stripped content tokens."""
    s = prompt.lower().replace("%", " percent ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    toks = sorted({t for t in s.split() if t and t not in _GROUP_STOPWORDS})
    if toks:
        return " ".join(toks)
    return s or prompt.strip().lower()


def grouped_train_val_split(
    items: List[Dict[str, str]],
    val_ratio: float = 0.08,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Split instruction pairs into train/val grouped by canonical topic signature."""
    if not items or val_ratio <= 0.0 or len(items) < 20:
        return list(items), []

    groups: Dict[str, List[Dict[str, str]]] = {}
    for item in items:
        sig = canonical_topic_signature(str(item.get("prompt", "")))
        groups.setdefault(sig, []).append(item)

    if len(groups) < 2:
        return list(items), []

    keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    target_val = max(1, int(round(len(items) * val_ratio)))
    val_items: List[Dict[str, str]] = []
    train_items: List[Dict[str, str]] = []

    for idx, k in enumerate(keys):
        grp = groups[k]
        remaining_groups = len(keys) - idx - 1
        if len(val_items) < target_val and remaining_groups >= 1 and (len(val_items) + len(grp) <= max(target_val + 4, int(len(items) * 0.25))):
            val_items.extend(grp)
        else:
            train_items.extend(grp)

    if not train_items:
        return list(items), []
    return train_items, val_items


def _supports_bf16_autocast(device: torch.device) -> bool:
    if device.type not in ("xpu", "cuda"):
        return False
    backend = getattr(torch, device.type, None)
    is_avail = getattr(backend, "is_available", None)
    is_bf16 = getattr(backend, "is_bf16_supported", None)
    return bool(callable(is_avail) and is_avail() and callable(is_bf16) and is_bf16())


# ────────────────────── INSTRUCTION DATASET ENCODER ──────────────────────────

class InstructDataset:
    """Tokenizes instruction pairs and applies target masking on prompt tokens."""

    def __init__(self, tokenizer: DynamicTokenizer, items: List[Dict[str, str]], max_seq_len: int = 128):
        if max_seq_len < 3:
            raise ValueError(f"max_seq_len must be >= 3, got {max_seq_len}")
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples: List[Tuple[List[int], List[int]]] = []
        self.dropped_count = 0

        for item in items:
            raw_prompt = str(item.get("prompt", "")).strip()
            raw_resp = str(item.get("response", "")).strip()
            if not raw_prompt or not raw_resp:
                self.dropped_count += 1
                continue

            prompt_text = f"User: {raw_prompt}\nKAIN: "
            resp_text = f"{raw_resp}"

            prompt_ids = tokenizer.encode(prompt_text)
            resp_ids = tokenizer.encode(resp_text) + [tokenizer.eos_id]
            if len(resp_ids) < 2 or not prompt_ids:
                self.dropped_count += 1
                continue

            # Guard against overly long prompts that would mask out all response targets.
            if len(prompt_ids) >= max_seq_len - 1:
                min_resp = min(len(resp_ids), max(2, min(16, max_seq_len // 4)))
                keep_prompt = max(1, max_seq_len - min_resp)
                prompt_ids = prompt_ids[-keep_prompt:]

            full_ids = prompt_ids + resp_ids
            if len(full_ids) > max_seq_len:
                full_ids = full_ids[:max_seq_len]

            idx = full_ids[:-1]
            target = full_ids[1:]

            # Mask prompt tokens in target with IGNORE_INDEX while leaving response + EOS unmasked.
            prompt_len = min(len(prompt_ids) - 1, len(target))
            for i in range(max(0, prompt_len)):
                target[i] = IGNORE_INDEX

            if not target or not any(t != IGNORE_INDEX for t in target):
                self.dropped_count += 1
                continue

            assert any(t != IGNORE_INDEX for t in target), "Sample contains zero unmasked targets"
            self.samples.append((idx, target))

        if self.dropped_count > 0:
            log.warning(f"InstructDataset skipped {self.dropped_count} empty/degenerate item(s) with zero unmasked targets.")

    def __len__(self) -> int:
        return len(self.samples)

    def get_batches(self, batch_size: int = 4, shuffle: bool = True) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        indices = list(range(len(self.samples)))
        if shuffle:
            random.shuffle(indices)

        batches = []
        for i in range(0, len(indices), batch_size):
            chunk = [self.samples[j] for j in indices[i:i + batch_size]]
            max_len = max(len(s[0]) for s in chunk)

            idx_batch = []
            tgt_batch = []
            for idx, tgt in chunk:
                pad_len = max_len - len(idx)
                idx_batch.append(idx + [PAD_ID] * pad_len)
                tgt_batch.append(tgt + [IGNORE_INDEX] * pad_len)

            x = torch.tensor(idx_batch, dtype=torch.long)
            y = torch.tensor(tgt_batch, dtype=torch.long)
            batches.append((x, y))

        return batches


# ────────────────────── INSTRUCT TRAINER ENGINE ──────────────────────────────

class KainInstructTrainer:
    def __init__(
        self,
        model_target: str = "5.5m",
        ckpt_override: Optional[str] = None,
        data_file: Optional[str] = None,
        max_seq_len: int = 256,
        auto_resume: bool = True,
        val_split: float = 0.08,
        split_seed: int = 42,
        items_override: Optional[List[Dict[str, str]]] = None,
        val_items_override: Optional[List[Dict[str, str]]] = None,
    ):
        # Device
        self.device, backend_desc = detect_best_device()
        log.info(f"Kain Instruct Trainer device: {backend_desc}")

        self.model_target = model_target.lower()
        self.max_seq_len = max_seq_len
        if ckpt_override:
            self.ckpt_path = Path(ckpt_override)
        elif self.model_target in ("100m", "base"):
            self.ckpt_path = CHECKPOINT_100M
        else:
            self.ckpt_path = CHECKPOINT_5M

        if auto_resume and not ckpt_override:
            latest = load_latest_pointer(self.ckpt_path)
            if latest.get("tier") == self.model_target and latest.get("latest_checkpoint") and Path(latest["latest_checkpoint"]).exists():
                self.ckpt_path = Path(latest["latest_checkpoint"])
                log.info(f"Auto-resuming from latest pointer: {self.ckpt_path}")

        log.info(f"Loading checkpoint from: {self.ckpt_path}")
        self.brain = AutonomousBrain.from_checkpoint(str(self.ckpt_path), device=str(self.device))
        self.tokenizer = self.brain.tokenizer
        self.model = self.brain.model.to(self.device)
        self.vocab_size = self.tokenizer.vocab_size
        param_count = sum(p.numel() for p in self.model.parameters())
        log.info(f"Model loaded: {param_count/1e6:.2f}M params ({param_count:,} weights), vocab={self.vocab_size}")

        # Load instruction items
        if items_override is not None:
            items = list(items_override)
            log.info(f"Loaded {len(items)} instruction pairs from memory override")
        else:
            corpus_path = Path(data_file) if data_file else DATA_FILE
            if corpus_path.exists():
                with open(corpus_path, "r", encoding="utf-8") as f:
                    items = json.load(f)
                log.info(f"Loaded {len(items)} instruction pairs from {corpus_path.name}")
            else:
                raise FileNotFoundError(f"Missing {corpus_path}")

        self.val_dataset: Optional[InstructDataset] = None
        if val_items_override is not None:
            train_items = items
            val_items = list(val_items_override)
        elif val_split > 0.0 and len(items) >= 20:
            train_items, val_items = grouped_train_val_split(items, val_ratio=val_split, seed=split_seed)
        else:
            train_items, val_items = items, []

        self.dataset = InstructDataset(self.tokenizer, train_items, max_seq_len=max_seq_len)
        self._init_dataset_ref = self.dataset
        if val_items:
            val_ds = InstructDataset(self.tokenizer, val_items, max_seq_len=max_seq_len)
            if len(val_ds) > 0:
                self.val_dataset = val_ds
                log.info(f"Grouped validation split: {len(self.dataset)} train / {len(self.val_dataset)} val samples")

    def _autocast_ctx(self, use_amp: bool):
        if use_amp:
            return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def evaluate_loss(
        self,
        dataset: Optional[InstructDataset] = None,
        batch_size: int = 8,
        use_amp: Optional[bool] = None,
    ) -> Optional[float]:
        ds = dataset if dataset is not None else self.val_dataset
        if ds is None or len(ds) == 0:
            return None
        amp_enabled = _supports_bf16_autocast(self.device) if use_amp is None else bool(use_amp)
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        try:
            for x, y in ds.get_batches(batch_size=batch_size, shuffle=False):
                valid = int((y != IGNORE_INDEX).sum().item())
                if valid == 0:
                    continue
                x = x.to(self.device)
                y = y.to(self.device)
                with self._autocast_ctx(amp_enabled):
                    _, loss = self.model(x, y)
                if loss is not None and torch.isfinite(loss):
                    total_loss += float(loss.item()) * valid
                    total_tokens += valid
        finally:
            if was_training:
                self.model.train()
        if total_tokens == 0:
            return None
        return total_loss / total_tokens

    def _build_optimizer(self, lr: float, weight_decay: float) -> torch.optim.AdamW:
        decay: List[torch.nn.Parameter] = []
        no_decay: List[torch.nn.Parameter] = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2 and not name.startswith(("tok_emb", "pos_emb")):
                decay.append(param)
            else:
                no_decay.append(param)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))

    def train(
        self,
        epochs: int = 20,
        lr: float = 3e-4,
        batch_size: int = 4,
        weight_decay: float = 0.05,
        use_amp: Optional[bool] = None,
        grad_clip: float = 1.0,
        min_loss_floor: Optional[float] = None,
        patience: Optional[int] = None,
        update_latest_pointer: bool = True,
        save_best_val: bool = True,
        val_dataset: Optional[InstructDataset] = None,
    ) -> Dict[str, Any]:
        """Train model with Target-Loss Masking, XPU bf16 autocast, and overfitting guards."""
        if len(self.dataset) == 0:
            raise ValueError("Training dataset is empty after target-mask filtering.")

        amp_enabled = _supports_bf16_autocast(self.device) if use_amp is None else bool(use_amp)
        active_val = val_dataset
        if active_val is None and self.dataset is self._init_dataset_ref:
            active_val = self.val_dataset

        param_m = sum(p.numel() for p in self.model.parameters()) / 1e6
        log.info(
            f"\n{'='*70}\n"
            f"STARTING CLAUDE-STYLE INSTRUCTION SFT ({self.model_target.upper()} - {param_m:.1f}M | "
            f"amp_bf16={amp_enabled} | wd={weight_decay})\n{'='*70}"
        )

        self.model.train()
        optimizer = self._build_optimizer(lr=lr, weight_decay=weight_decay)
        steps_per_epoch = max(1, math.ceil(len(self.dataset) / max(1, batch_size)))
        total_steps = max(1, epochs * steps_per_epoch)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

        t0 = time.time()
        last_save = time.time()
        avg_loss = 0.0
        val_loss: Optional[float] = None
        best_val_loss = float("inf")
        best_epoch = 0
        best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
        epochs_no_improve = 0
        epochs_run = 0
        skipped_steps = 0
        stopped_reason = "completed"
        epoch_history: List[Dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            batches = self.dataset.get_batches(batch_size=batch_size, shuffle=True)
            epoch_loss = 0.0
            valid_batches = 0

            for x, y in batches:
                if not torch.any(y != IGNORE_INDEX):
                    skipped_steps += 1
                    log.warning("Skipping batch with zero unmasked targets.")
                    continue

                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                with self._autocast_ctx(amp_enabled):
                    _, loss = self.model(x, y)

                if loss is None or not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    skipped_steps += 1
                    log.warning("Non-finite loss encountered; optimizer step skipped.")
                    continue

                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                if not math.isfinite(float(grad_norm)):
                    optimizer.zero_grad(set_to_none=True)
                    skipped_steps += 1
                    log.warning(f"Non-finite gradient norm ({grad_norm}); optimizer step skipped.")
                    continue

                optimizer.step()
                scheduler.step()

                # Coherent step and token tracking on AutonomousBrain
                self.brain.tokens_seen += int((x != PAD_ID).sum().item())
                self.brain.engine.scheduler.global_step += 1
                self.brain.engine.scheduler.pos += 1

                epoch_loss += float(loss.item())
                valid_batches += 1

            epochs_run = epoch
            avg_loss = epoch_loss / max(1, valid_batches)
            current_lr = optimizer.param_groups[0]["lr"]
            val_loss = self.evaluate_loss(active_val, batch_size=max(8, batch_size), use_amp=amp_enabled)

            val_str = f" | Val Loss: {val_loss:.4f}" if val_loss is not None else ""
            log.info(
                f"Epoch {epoch:2d}/{epochs} | Target-Masked Loss: {avg_loss:.4f}{val_str} | "
                f"LR: {current_lr:.2e} | Skipped: {skipped_steps} | Elapsed: {time.time()-t0:.1f}s"
            )
            epoch_history.append({
                "epoch": epoch,
                "train_loss": round(avg_loss, 6),
                "val_loss": round(val_loss, 6) if val_loss is not None else None,
                "lr": current_lr,
                "skipped_steps": skipped_steps,
            })

            if val_loss is not None:
                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    epochs_no_improve = 0
                    if save_best_val:
                        best_state_cpu = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    epochs_no_improve += 1

                if patience is not None and epochs_no_improve >= patience:
                    stopped_reason = f"early_stop_val_patience_{patience}"
                    log.info(f"Early stopping at epoch {epoch}: val_loss did not improve for {patience} epochs (best={best_val_loss:.4f} at epoch {best_epoch}).")
                    break

            if min_loss_floor is not None and avg_loss <= min_loss_floor:
                stopped_reason = f"min_loss_floor_{min_loss_floor}"
                log.info(f"Stopping at epoch {epoch}: train_loss {avg_loss:.4f} reached min_loss_floor {min_loss_floor:.4f}.")
                break

            # Periodic checkpoint every 3 minutes
            if time.time() - last_save >= 180:
                self.brain.save_checkpoint(str(self.ckpt_path))
                if update_latest_pointer:
                    save_latest_pointer(self.ckpt_path, self.model_target, epoch=epoch, loss=avg_loss)
                last_save = time.time()
                log.info(f"Periodic checkpoint saved (epoch {epoch}, update_latest_pointer={update_latest_pointer}).")

        if save_best_val and best_state_cpu is not None and val_loss is not None and val_loss > best_val_loss + 1e-3:
            log.info(f"Restoring best validation weights from epoch {best_epoch} (val_loss={best_val_loss:.4f} vs final={val_loss:.4f}).")
            with torch.no_grad():
                for name, tensor in self.model.state_dict().items():
                    if name in best_state_cpu:
                        tensor.copy_(best_state_cpu[name].to(device=tensor.device, dtype=tensor.dtype))
            # Re-tie head weight after state copy
            self.model.head.weight = self.model.tok_emb.weight
            val_loss = best_val_loss

        # Save checkpoint
        log.info(f"Saving instruct-tuned checkpoint back to {self.ckpt_path}...")
        self.brain.save_checkpoint(str(self.ckpt_path))
        if self.model_target in ("5.5m", "instruct") and update_latest_pointer:
            self.brain.save_checkpoint(str(ROOT_DIR / "kain_checkpoint.pt"))
        if update_latest_pointer:
            save_latest_pointer(
                self.ckpt_path,
                self.model_target,
                epoch=best_epoch if (save_best_val and best_state_cpu is not None) else epochs_run,
                loss=avg_loss,
            )
            log.info("Checkpoint saved successfully & latest pointer updated!")
        else:
            log.info("Checkpoint saved successfully (latest pointer left untouched).")

        return {
            "epochs_run": epochs_run,
            "best_epoch": best_epoch if best_state_cpu is not None else epochs_run,
            "train_loss": round(avg_loss, 6),
            "val_loss": round(val_loss, 6) if val_loss is not None else None,
            "best_val_loss": round(best_val_loss, 6) if math.isfinite(best_val_loss) else None,
            "skipped_steps": skipped_steps,
            "stopped_reason": stopped_reason,
            "global_step": self.brain.global_step,
            "tokens_seen": self.brain.tokens_seen,
            "elapsed_sec": round(time.time() - t0, 2),
            "epoch_history": epoch_history,
        }

    @torch.no_grad()
    def test_generation(self, test_prompts: Optional[List[str]] = None):
        """Generate test responses with strict EOS termination and repetition penalty."""
        self.model.eval()
        if test_prompts is None:
            test_prompts = [
                "Hello KAIN, who are you?",
                "What is the capital of France?",
                "What is the speed of light in a vacuum?",
                "What is DNA?",
                "What is 7 times 8?",
                "How do you reverse a string in Python?",
                "When was the Industrial Revolution?",
                "What is the Socratic method?"
            ]

        print("\n" + "=" * 70)
        print(f" KAIN ({self.model_target.upper()}) CLAUDE-STYLE INSTRUCTION GENERATION TEST")
        print("=" * 70)

        for prompt in test_prompts:
            fmt = f"User: {prompt}\nKAIN: "
            toks = self.tokenizer.encode(fmt)
            inp = torch.tensor([toks], dtype=torch.long, device=self.device)

            gen = []
            for _ in range(180):
                logits, _ = self.model(inp[:, -self.model.config.block_size:])
                next_logits = logits[0, -1, :].clone()
                recent = set(inp[0, -10:].tolist())
                for t in recent:
                    next_logits[t] -= 1.0
                probs = F.softmax(next_logits / 0.35, dim=-1)
                v, idxs = torch.topk(probs, min(20, probs.size(-1)))
                probs_filtered = v / v.sum()
                choice = torch.multinomial(probs_filtered, 1)
                next_tok = idxs[choice].view(1, 1)
                inp = torch.cat([inp, next_tok], dim=1)
                tok_id = next_tok.item()

                if tok_id == self.tokenizer.eos_id:
                    break
                gen.append(tok_id)

            reply = self.tokenizer.decode(gen).strip()
            if "User:" in reply:
                reply = reply.split("User:")[0].strip()
            print(f"\nUser: {prompt}")
            print(f"KAIN: {reply}")

        print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="5.5m", choices=["5.5m", "100m", "base", "instruct"], help="Target model tier")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--corpus", type=str, default=None, help="Path to JSON corpus file")
    parser.add_argument("--max-seq-len", type=int, default=256, help="Max sequence length for SFT")
    parser.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience on val_loss")
    parser.add_argument("--min-loss-floor", type=float, default=None, help="Stop early if train loss <= floor")
    parser.add_argument("--val-split", type=float, default=0.08, help="Grouped validation fraction")
    parser.add_argument("--no-pointer-update", action="store_true", help="Do not update latest_checkpoint.json")
    args = parser.parse_args()

    default_lr = 1e-4 if args.model in ("100m", "base") else 3e-4
    chosen_lr = args.lr if args.lr is not None else default_lr

    trainer = KainInstructTrainer(
        model_target=args.model,
        data_file=args.corpus,
        max_seq_len=args.max_seq_len,
        val_split=args.val_split,
    )
    trainer.train(
        epochs=args.epochs,
        lr=chosen_lr,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        patience=args.patience,
        min_loss_floor=args.min_loss_floor,
        update_latest_pointer=not args.no_pointer_update,
    )
    trainer.test_generation()
