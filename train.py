"""Train an empty AutonomousBrain on as much text as you can give it.

Examples
--------
  # build manifest.json first with explicit train, validation, and sealed test files
  python dataset_manifest.py build --train train1.txt train2.txt --validation validation.txt --test new_unseen_test.txt

  # train only on the manifest's train split; validation is measured, test is not scored here
  python train.py --manifest manifest.json --preset tiny --checkpoint kain_candidate_next.pt

Each sub-folder name becomes a "domain" so rehearsal memory stays balanced across
sources (e.g. corpus/books, corpus/code, corpus/recipes).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import logging
import os
import sys
import time
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw

from core import AutonomousBrain
from dataset_manifest import DEFAULT_MANIFEST, load_manifest
from dotenv import load_dotenv
from examiner import evaluate_language_model
from network import PRESETS
from streaming import expand_paths, sample_text
from training.prepare_data import FORMAT as MEMMAP_FORMAT, load_memmaps
from training_lock import CheckpointBusyError, CheckpointLock

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
_configured_checkpoint = Path(os.getenv("BRAIN_CHECKPOINT", "kain_checkpoint.pt")).expanduser()
DEFAULT_CHECKPOINT = (_configured_checkpoint if _configured_checkpoint.is_absolute()
                      else ROOT / _configured_checkpoint).resolve()


def domain_of(path: str) -> str:
    return os.path.basename(os.path.dirname(os.path.abspath(path))) or "corpus"


def _evaluate_validation(brain: AutonomousBrain, paths: List[Path],
                         token_map=None, document_offsets=None) -> dict[str, float | None]:
    def documents():
        if token_map is not None and document_offsets is not None:
            for start, end in document_offsets:
                yield token_map[int(start):int(end)]
        else:
            for path in paths:
                yield path.read_text(encoding="utf-8")

    score = evaluate_language_model(brain, documents())
    return {
        "loss": score.mean_nll,
        "perplexity": score.perplexity,
        "metabolic_cost": score.metabolic_cost,
    }


def _append_training_row(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _draw_loss_chart(csv_path: Path, output_path: Path, run_id: str) -> None:
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["run_id"] == run_id]
    width, height, pad = 800, 440, 55
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.line((pad, pad, pad, height - pad), fill="black", width=2)
    draw.line((pad, height - pad, width - pad, height - pad), fill="black", width=2)
    values = [float(row[key]) for row in rows for key in ("train_loss", "val_loss")]
    low, high = min(values), max(values)
    spread = max(high - low, 1e-9)
    for column, color in (("train_loss", "#2563eb"), ("val_loss", "#dc2626")):
        points = []
        for index, row in enumerate(rows):
            x = pad + index * (width - 2 * pad) // max(1, len(rows) - 1)
            y = height - pad - int((float(row[column]) - low) / spread * (height - 2 * pad))
            points.append((x, y))
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for x, y in points:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    draw.text((pad, 18), "Blue: train loss | Red: validation loss", fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _write_samples(brain: AutonomousBrain, output_path: Path, count: int, seed: int) -> None:
    import torch

    prompts = ["Arithmetic practice", "A sum is", "Two numbers", "Addition practice"]
    torch.manual_seed(seed)
    samples = [brain.generate(prompts[index % len(prompts)], max_new_tokens=20,
                              temperature=0.8, top_k=20) for index in range(count)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Fixed-seed KAIN_AI samples", "", f"Seed: {seed}", "",
             "These are raw outputs from the random-init model after the recorded run.", ""]
    lines.extend(f"{index}. {sample}" for index, sample in enumerate(samples, start=1))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _train_checkpoint(args, files: List[str], validation_paths: List[Path], log) -> int:
    train_map = validation_map = memmap_metadata = None
    if args.memmap_dir is not None:
        try:
            train_map, validation_map, memmap_metadata = load_memmaps(args.memmap_dir, args.manifest)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.error("training refused: token memmaps are invalid: %s", exc)
            return 2
        if memmap_metadata.get("format") != MEMMAP_FORMAT:
            log.error("training refused: token memmap format is unsupported")
            return 2

    if os.path.exists(args.checkpoint):
        brain = AutonomousBrain.from_checkpoint(args.checkpoint, device=args.device)
        if train_map is not None and brain.tokenizer.vocab_size != int(memmap_metadata["tokenizer"]["vocab_size"]):
            log.error("training refused: byte memmaps require a fresh/base-byte tokenizer checkpoint")
            return 2
        if args.ontic_monad:
            brain.enable_ontic_monads()
        log.info("resumed from %s at step %d (vocab %d)", args.checkpoint, brain.global_step, brain.model.vocab_size)
    else:
        brain = AutonomousBrain.from_preset(
            args.preset, device=args.device, seed=args.seed, ontic_monad=args.ontic_monad,
            max_vocab_size=259 if train_map is not None else 32768,
        )
        log.info(
            "new '%s' brain on %s: %s parameters",
            args.preset, brain.device, f"{brain.model.num_parameters():,}",
        )
        if train_map is None:
            sample = sample_text(files, int(args.bootstrap_mb * 1_000_000))
            brain.bootstrap_tokenizer([sample], target_vocab_size=args.vocab_size, sample_chars=len(sample) + 1)
        log.info("vocabulary ready: %d tokens, %s parameters", brain.model.vocab_size, f"{brain.model.num_parameters():,}")
        # Create a clean checkpoint before the first data segment. Interruption
        # recovery can then start from a known complete model state.
        brain.save_checkpoint(args.checkpoint)

    # Freeze both merges and novel-character promotion for comparable held-out
    # scores. New-brain bootstrap is drawn only from the manifest train split.
    brain.tokenizer.configure_growth(max_merges_per_expand=0, add_new_chars=False)
    validation_offsets = memmap_metadata["document_offsets"]["validation"] if memmap_metadata else None
    validation_before = _evaluate_validation(brain, validation_paths, validation_map, validation_offsets)
    train_probe = sample_text(files, min(50_000, max(1, sum(Path(path).stat().st_size for path in files))))
    train_loss_before = brain.evaluate_loss(train_probe)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_started = time.perf_counter()
    _append_training_row(args.run_log, {
        "run_id": run_id, "phase": "before", "step": brain.global_step,
        "train_loss": f"{train_loss_before:.8f}",
        "val_loss": f"{float(validation_before['loss']):.8f}",
        "tokens_per_sec": 0.0, "parameters": brain.model.num_parameters(),
        "elapsed_seconds": 0.0,
    })
    before_cost = validation_before["metabolic_cost"]
    cost_display = f"{before_cost:.4f}" if before_cost is not None else "disabled"
    log.info("validation loss before training: %.4f | perplexity %.3f | metabolic cost %s",
             validation_before["loss"], validation_before["perplexity"], cost_display)

    try:
        start_sweep = 0
        cursor = brain._data_cursor
        if cursor:
            resume_seed = cursor.get("next_seed") if cursor.get("pass_complete") else cursor.get("shuffle_seed")
            if isinstance(resume_seed, int):
                candidate = resume_seed - args.seed
                if 0 <= candidate < args.passes:
                    start_sweep = candidate
                    log.info("resuming data pass %d/%d from the saved file cursor", candidate + 1, args.passes)
        for sweep in range(start_sweep, args.passes):
            log.info("=== pass %d / %d ===", sweep + 1, args.passes)
            if train_map is not None:
                report = brain.feed_token_memmap(
                    str(Path(args.memmap_dir) / "train.bin"),
                    chunk_tokens=args.memmap_chunk_tokens,
                    domain="manifest-train-memmap", shuffle_seed=args.seed + sweep,
                    epochs=args.epochs_per_chunk,
                    checkpoint_path=args.checkpoint,
                )
            else:
                report = brain.feed_files(
                    files,
                    domain=domain_of,
                    shuffle_seed=args.seed + sweep,
                    epochs=args.epochs_per_chunk,
                    chunk_chars=args.chunk_chars,
                    checkpoint_path=args.checkpoint,
                    checkpoint_every=args.save_every,
                )
            log.info(
                "pass done: %d updates, %.0f tok/s, loss %.4f -> %.4f, metabolic cost %s",
                report.steps, report.tokens_per_sec, report.head_mean(10), report.tail_mean(10),
                (f"{report.mean_metabolic_cost:.4f}"
                 if report.mean_metabolic_cost is not None else "disabled"),
            )
            brain.save_checkpoint(args.checkpoint)
            validation_after_pass = _evaluate_validation(brain, validation_paths, validation_map, validation_offsets)
            _append_training_row(args.run_log, {
                "run_id": run_id, "phase": f"pass_{sweep + 1}", "step": brain.global_step,
                "train_loss": f"{report.tail_mean(10):.8f}",
                "val_loss": f"{float(validation_after_pass['loss']):.8f}",
                "tokens_per_sec": f"{report.tokens_per_sec:.4f}",
                "parameters": brain.model.num_parameters(),
                "elapsed_seconds": f"{time.perf_counter() - run_started:.4f}",
            })
        validation_after = _evaluate_validation(brain, validation_paths, validation_map, validation_offsets)
        after_cost = validation_after["metabolic_cost"]
        cost_display = f"{after_cost:.4f}" if after_cost is not None else "disabled"
        log.info(
            "validation loss after training: %.4f (change %+.4f) | perplexity %.3f | metabolic cost %s",
            validation_after["loss"],
            validation_after["loss"] - validation_before["loss"],
            validation_after["perplexity"],
            cost_display,
        )
    except KeyboardInterrupt:
        log.warning("interrupted: resuming from the latest complete-segment checkpoint")
        return 130

    print("\n--- sample ---")
    print(args.prompt + brain.generate(args.prompt, max_new_tokens=200, temperature=0.8, top_k=40))
    _draw_loss_chart(args.run_log, args.loss_plot, run_id)
    _write_samples(brain, args.samples_output, args.sample_count, args.sample_seed)
    print(f"Training evidence saved: {args.run_log}, {args.loss_plot}, {args.samples_output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train / continue training an AutonomousBrain.")
    parser.add_argument("--preset", default="base", choices=sorted(PRESETS), help="model size for a NEW brain")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="required hash-pinned train/validation/test manifest (default: manifest.json)")
    parser.add_argument("--memmap-dir", type=Path,
                        help="optional directory created by python -m training.prepare_data")
    parser.add_argument("--memmap-chunk-tokens", type=int, default=65_536,
                        help="token IDs per streamed memmap chunk")
    parser.add_argument("--data", nargs="+",
                        help="optional compatibility check; must exactly match manifest train files")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT),
                        help="resume from / save to this file (defaults to BRAIN_CHECKPOINT or the project checkpoint)")
    parser.add_argument("--passes", type=int, default=1, help="how many times to sweep over the data")
    parser.add_argument("--epochs-per-chunk", type=int, default=1, help="repeat each chunk this many times")
    parser.add_argument("--chunk-chars", type=int, default=1_000_000, help="characters read per ingestion step")
    parser.add_argument("--vocab-size", type=int, default=32000, help="tokenizer size to pre-learn (new brain only)")
    parser.add_argument("--merges-per-chunk", type=int, default=64,
                        help="new subwords learned per chunk after bootstrap (0 = freeze the vocabulary)")
    parser.add_argument("--bootstrap-mb", type=float, default=20.0, help="MB of text sampled to learn the vocabulary")
    parser.add_argument("--save-every", type=int, default=1, help="autosave every N chunks (1 saves every complete chunk)")
    parser.add_argument("--device", default="cpu",
                        help="training device (CPU by default; request another device explicitly after validating it)")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--prompt", default="The ", help="prompt for the final sample")
    parser.add_argument("--run-log", type=Path, default=ROOT / "reports" / "train_log.csv")
    parser.add_argument("--loss-plot", type=Path, default=ROOT / "loss.png")
    parser.add_argument("--samples-output", type=Path, default=ROOT / "samples.md")
    parser.add_argument("--sample-count", type=int, default=20)
    parser.add_argument("--sample-seed", type=int, default=20261105)
    parser.add_argument("--ontic-monad", action="store_true",
                        help="enable bounded novelty memories and report their measured residual cost")
    args = parser.parse_args()

    if args.passes < 1 or args.epochs_per_chunk < 1 or args.chunk_chars < 1 or args.memmap_chunk_tokens < 1:
        parser.error("--passes, --epochs-per-chunk, and --chunk-chars must be >= 1")
    if args.save_every < 0 or args.bootstrap_mb < 0 or args.merges_per_chunk < 0:
        parser.error("--save-every, --bootstrap-mb, and --merges-per-chunk must be >= 0")
    if args.vocab_size < 1 or args.sample_count < 1:
        parser.error("--vocab-size and --sample-count must be >= 1")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("train")

    try:
        manifest = load_manifest(args.manifest)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        log.error("training refused: a valid, unchanged manifest with train/validation/test files is required: %s", exc)
        return 2

    files = [str(path) for path in manifest.train]
    validation_paths = list(manifest.validation)
    if args.data:
        try:
            requested = {os.path.normcase(os.path.abspath(path)) for path in expand_paths(args.data)}
        except (OSError, FileNotFoundError) as exc:
            log.error("training refused: --data does not match a valid manifest: %s", exc)
            return 2
        recorded = {os.path.normcase(os.path.abspath(path)) for path in files}
        if requested != recorded:
            log.error("training refused: --data must exactly match the manifest train split")
            return 2
    log.info("verified manifest %s: %d train, %d validation, %d sealed test file(s)",
             manifest.path, len(manifest.train), len(manifest.validation), len(manifest.test))

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    protected_paths = {
        os.path.normcase(str(path.resolve()))
        for path in (*manifest.train, *manifest.validation, *manifest.test, manifest.path)
    }
    if os.path.normcase(str(checkpoint)) in protected_paths:
        log.error("training refused: checkpoint path must not overwrite a manifest or corpus source")
        return 2
    args.checkpoint = str(checkpoint)
    try:
        with CheckpointLock(checkpoint):
            return _train_checkpoint(args, files, validation_paths, log)
    except CheckpointBusyError as exc:
        log.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
