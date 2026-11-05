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
import logging
import os
import sys
from pathlib import Path
from typing import List

from core import AutonomousBrain
from dataset_manifest import DEFAULT_MANIFEST, load_manifest
from dotenv import load_dotenv
from examiner import evaluate_language_model
from network import PRESETS
from streaming import expand_paths, sample_text
from training_lock import CheckpointBusyError, CheckpointLock

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
_configured_checkpoint = Path(os.getenv("BRAIN_CHECKPOINT", "kain_checkpoint.pt")).expanduser()
DEFAULT_CHECKPOINT = (_configured_checkpoint if _configured_checkpoint.is_absolute()
                      else ROOT / _configured_checkpoint).resolve()


def domain_of(path: str) -> str:
    return os.path.basename(os.path.dirname(os.path.abspath(path))) or "corpus"


def _evaluate_validation(brain: AutonomousBrain, paths: List[Path]) -> dict[str, float | None]:
    def documents():
        for path in paths:
            yield path.read_text(encoding="utf-8")

    score = evaluate_language_model(brain, documents())
    return {
        "loss": score.mean_nll,
        "perplexity": score.perplexity,
        "metabolic_cost": score.metabolic_cost,
    }


def _train_checkpoint(args, files: List[str], validation_paths: List[Path], log) -> int:
    if os.path.exists(args.checkpoint):
        brain = AutonomousBrain.from_checkpoint(args.checkpoint, device=args.device)
        if args.ontic_monad:
            brain.enable_ontic_monads()
        log.info("resumed from %s at step %d (vocab %d)", args.checkpoint, brain.global_step, brain.model.vocab_size)
    else:
        brain = AutonomousBrain.from_preset(
            args.preset, device=args.device, seed=args.seed, ontic_monad=args.ontic_monad
        )
        log.info(
            "new '%s' brain on %s: %s parameters",
            args.preset, brain.device, f"{brain.model.num_parameters():,}",
        )
        sample = sample_text(files, int(args.bootstrap_mb * 1_000_000))
        brain.bootstrap_tokenizer([sample], target_vocab_size=args.vocab_size, sample_chars=len(sample) + 1)
        log.info("vocabulary ready: %d tokens, %s parameters", brain.model.vocab_size, f"{brain.model.num_parameters():,}")

    # Freeze both merges and novel-character promotion for comparable held-out
    # scores. New-brain bootstrap is drawn only from the manifest train split.
    brain.tokenizer.configure_growth(max_merges_per_expand=0, add_new_chars=False)
    validation_before = _evaluate_validation(brain, validation_paths)
    before_cost = validation_before["metabolic_cost"]
    cost_display = f"{before_cost:.4f}" if before_cost is not None else "disabled"
    log.info("validation loss before training: %.4f | perplexity %.3f | metabolic cost %s",
             validation_before["loss"], validation_before["perplexity"], cost_display)

    try:
        for sweep in range(args.passes):
            log.info("=== pass %d / %d ===", sweep + 1, args.passes)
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
        validation_after = _evaluate_validation(brain, validation_paths)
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
        log.warning("interrupted: saving checkpoint before exit")
        brain.save_checkpoint(args.checkpoint)
        return 130

    print("\n--- sample ---")
    print(args.prompt + brain.generate(args.prompt, max_new_tokens=200, temperature=0.8, top_k=40))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train / continue training an AutonomousBrain.")
    parser.add_argument("--preset", default="base", choices=sorted(PRESETS), help="model size for a NEW brain")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="required hash-pinned train/validation/test manifest (default: manifest.json)")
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
    parser.add_argument("--save-every", type=int, default=20, help="autosave every N chunks")
    parser.add_argument("--device", default="cpu",
                        help="training device (CPU by default; request another device explicitly after validating it)")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--prompt", default="The ", help="prompt for the final sample")
    parser.add_argument("--ontic-monad", action="store_true",
                        help="enable bounded novelty memories and report their measured residual cost")
    args = parser.parse_args()

    if args.passes < 1 or args.epochs_per_chunk < 1 or args.chunk_chars < 1:
        parser.error("--passes, --epochs-per-chunk, and --chunk-chars must be >= 1")
    if args.save_every < 0 or args.bootstrap_mb < 0 or args.merges_per_chunk < 0:
        parser.error("--save-every, --bootstrap-mb, and --merges-per-chunk must be >= 0")
    if args.vocab_size < 1:
        parser.error("--vocab-size must be >= 1")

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
