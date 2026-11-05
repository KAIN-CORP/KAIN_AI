"""Prepare and promote isolated KAIN training candidates.

Typical workflow:
    python candidate_workflow.py start
    # Train only against kain_candidate.pt.
    python meta_learning_eval.py --checkpoint kain_candidate.pt
    python candidate_workflow.py promote --baseline-report ... --candidate-report ... --target-family ...

The start command never overwrites an existing candidate. Promotion verifies
both evaluation reports and their checkpoint hashes, preserves a dated backup,
and atomically replaces the active checkpoint only after all gates pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from collections.abc import Iterator

from training_lock import CheckpointLock


ROOT = Path(__file__).resolve().parent
DEFAULT_ACTIVE = ROOT / "kain_checkpoint.pt"
DEFAULT_CANDIDATE = ROOT / "kain_candidate_next.pt"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _lock_paths(paths: list[Path]) -> Iterator[None]:
    """Acquire all checkpoint locks in stable path order to avoid deadlocks."""
    with ExitStack() as stack:
        for path in sorted({p.resolve() for p in paths}, key=lambda item: os.path.normcase(str(item))):
            stack.enter_context(CheckpointLock(path))
        yield


def _same_file_path(first: Path, second: Path) -> bool:
    return os.path.normcase(str(first.resolve())) == os.path.normcase(str(second.resolve()))


def start_candidate(active: Path, candidate: Path) -> str:
    active, candidate = active.expanduser().resolve(), candidate.expanduser().resolve()
    if _same_file_path(active, candidate):
        raise ValueError("active and candidate checkpoints must be different files")
    with _lock_paths([active, candidate]):
        if not active.is_file():
            raise FileNotFoundError(f"active checkpoint not found: {active}")
        if candidate.exists():
            raise FileExistsError(
                f"candidate already exists: {candidate}. Preserve or inspect it before starting another run."
            )
        candidate.parent.mkdir(parents=True, exist_ok=True)
        temporary = candidate.with_name(candidate.name + ".start.tmp")
        try:
            shutil.copy2(active, temporary)
            source_hash = _sha256(active)
            if _sha256(temporary) != source_hash:
                raise IOError("candidate copy failed SHA-256 verification")
            os.replace(temporary, candidate)
        finally:
            temporary.unlink(missing_ok=True)
    return source_hash


def _load_report(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read evaluation report {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("benchmark") != "kain_meta_learning_v1":
        raise ValueError(f"unsupported or malformed evaluation report: {path}")
    return data


def _validated_scores(report: dict[str, Any], label: str) -> dict[str, float]:
    scores = report.get("scores")
    if not isinstance(scores, dict) or not scores:
        raise ValueError(f"{label} report has no per-family scores")
    result: dict[str, float] = {}
    for family, score in scores.items():
        if not isinstance(score, dict):
            raise ValueError(f"{label} report has invalid score for {family}")
        try:
            correct, total, accuracy = int(score["correct"]), int(score["total"]), float(score["accuracy"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} report has incomplete score for {family}") from exc
        if total < 1 or not 0 <= correct <= total or not 0.0 <= accuracy <= 1.0:
            raise ValueError(f"{label} report has out-of-range score for {family}")
        if abs(accuracy - correct / total) > 1e-9:
            raise ValueError(f"{label} report score does not match count for {family}")
        result[str(family)] = accuracy
    return result


def promote_candidate(active: Path, candidate: Path, baseline_report: Path,
                      candidate_report: Path, target_family: str,
                      max_regression: float = 0.02) -> tuple[Path, Path, dict[str, Any]]:
    active, candidate = active.expanduser().resolve(), candidate.expanduser().resolve()
    baseline_report = baseline_report.expanduser().resolve()
    candidate_report = candidate_report.expanduser().resolve()
    if _same_file_path(active, candidate):
        raise ValueError("active and candidate checkpoints must be different files")
    if not 0.0 <= max_regression <= 1.0:
        raise ValueError("max_regression must be between 0 and 1")

    with _lock_paths([active, candidate]):
        if not active.is_file() or not candidate.is_file():
            raise FileNotFoundError("both active and candidate checkpoints must exist")
        baseline = _load_report(baseline_report)
        proposed = _load_report(candidate_report)
        base_scores = _validated_scores(baseline, "baseline")
        candidate_scores = _validated_scores(proposed, "candidate")
        for key in ("seed", "tasks_per_family"):
            if baseline.get(key) != proposed.get(key):
                raise ValueError(f"reports used different {key}; promotion is refused")
        if set(base_scores) != set(candidate_scores):
            raise ValueError("reports do not cover the same task families")
        if target_family not in base_scores:
            raise ValueError(f"unknown target family {target_family!r}; choose from {sorted(base_scores)}")
        if _sha256(active) != baseline.get("checkpoint_sha256"):
            raise ValueError("active checkpoint no longer matches the baseline report")
        if _sha256(candidate) != proposed.get("checkpoint_sha256"):
            raise ValueError("candidate checkpoint no longer matches the candidate report")

        target_gain = candidate_scores[target_family] - base_scores[target_family]
        regressions = {
            family: base_scores[family] - candidate_scores[family]
            for family in base_scores
            if base_scores[family] - candidate_scores[family] > max_regression
        }
        if target_gain <= 0.0:
            raise ValueError(f"target family {target_family} did not improve; candidate was not promoted")
        if regressions:
            detail = ", ".join(f"{name}: {drop:.1%}" for name, drop in sorted(regressions.items()))
            raise ValueError(f"regression gate failed ({detail}); candidate was not promoted")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = active.with_name(f"{active.stem}.pre-promotion-{stamp}{active.suffix}")
        shutil.copy2(active, backup)
        if _sha256(backup) != baseline["checkpoint_sha256"]:
            backup.unlink(missing_ok=True)
            raise IOError("active checkpoint backup failed verification; promotion was stopped")

        temporary = active.with_name(active.name + ".promotion.tmp")
        try:
            shutil.copy2(candidate, temporary)
            candidate_hash = _sha256(candidate)
            if _sha256(temporary) != candidate_hash:
                raise IOError("candidate copy failed verification; active checkpoint was not replaced")
            os.replace(temporary, active)
        finally:
            temporary.unlink(missing_ok=True)

        summary = {
            "target_family": target_family,
            "target_gain": target_gain,
            "max_regression": max_regression,
            "scores_before": base_scores,
            "scores_after": candidate_scores,
            "promoted_sha256": _sha256(active),
        }
    return active, backup, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely prepare or promote a KAIN candidate checkpoint.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    start = subparsers.add_parser("start", help="copy active checkpoint into a new candidate file")
    start.add_argument("--active", type=Path, default=DEFAULT_ACTIVE)
    start.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)

    promote = subparsers.add_parser("promote", help="promote a candidate that passes evaluation gates")
    promote.add_argument("--active", type=Path, default=DEFAULT_ACTIVE)
    promote.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    promote.add_argument("--baseline-report", type=Path, required=True)
    promote.add_argument("--candidate-report", type=Path, required=True)
    promote.add_argument("--target-family", required=True)
    promote.add_argument("--max-regression", type=float, default=0.02)
    args = parser.parse_args()
    try:
        if args.command == "start":
            source_hash = start_candidate(args.active, args.candidate)
            print(f"Candidate created: {args.candidate.resolve()}")
            print(f"Copied from active checkpoint SHA-256: {source_hash}")
            print("Train only against this candidate file. The active checkpoint was not changed.")
        else:
            active, backup, summary = promote_candidate(
                args.active, args.candidate, args.baseline_report, args.candidate_report,
                args.target_family, args.max_regression,
            )
            print(f"Promoted candidate to: {active}")
            print(f"Previous active checkpoint backed up to: {backup}")
            print(json.dumps(summary, indent=2))
    except Exception as exc:
        parser.exit(1, f"Candidate workflow failed: {type(exc).__name__}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
