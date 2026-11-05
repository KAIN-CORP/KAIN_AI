"""Read-only benchmark for learning a rule from examples and transferring it.

This file generates a deterministic evaluation set from a fixed seed. Do not
use its prompts as training data. It loads a checkpoint for inference only,
records the checkpoint hash, and writes a JSON report under eval_reports/.

The benchmark is an early measurement tool, not proof of general intelligence
or human-like learning. It currently covers small symbolic task families.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from core import AutonomousBrain
from training_lock import CheckpointLock


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "kain_checkpoint.pt"
DEFAULT_REPORT_DIR = ROOT / "eval_reports"
DEFAULT_SEED = 20261028


@dataclass(frozen=True)
class EvalTask:
    family: str
    index: int
    prompt: str
    expected: str
    answer_type: str


def _symbolic_tasks(rng: random.Random, count: int) -> list[EvalTask]:
    tasks: list[EvalTask] = []

    # Learn an affine rule from demonstrations, then apply it outside the
    # demonstrated input range. The rule family is specified to avoid ambiguity.
    for index in range(count):
        multiplier = rng.randint(2, 7)
        offset = rng.randint(-9, 9)
        inputs = rng.sample(range(1, 9), 3)
        query = rng.randint(12, 30)
        examples = "; ".join(f"{x} -> {multiplier * x + offset}" for x in inputs)
        prompt = (
            "User: Infer the hidden rule. It has the form output = a * input + b, "
            f"where a and b are fixed integers. Examples: {examples}. "
            f"Give only the output for input {query}, as one integer.\nKAIN:"
        )
        tasks.append(EvalTask("affine_rule_transfer", index, prompt,
                              str(multiplier * query + offset), "integer"))

    # Infer one of four clearly specified string transformations from examples.
    transforms: dict[str, Callable[[str], str]] = {
        "reverse": lambda value: value[::-1],
        "rotate_left": lambda value: value[1:] + value[:1],
        "swap_ends": lambda value: value[-1] + value[1:-1] + value[0],
        "duplicate_each": lambda value: "".join(char * 2 for char in value),
    }
    for index in range(count):
        rule_name = rng.choice(tuple(transforms))
        transform = transforms[rule_name]
        examples = ["".join(rng.choice("abcdef") for _ in range(6)) for _ in range(2)]
        query = "".join(rng.choice("abcdef") for _ in range(7))
        demonstrations = "; ".join(f"{value} -> {transform(value)}" for value in examples)
        prompt = (
            "User: One hidden rule is used for every string. It is exactly one of: "
            "reverse the string, rotate it left by one character, swap its first and last "
            "characters, or duplicate every character. Infer the rule from these examples: "
            f"{demonstrations}. Apply it to {query}. Return only the result in square brackets.\nKAIN:"
        )
        tasks.append(EvalTask("string_rule_transfer", index, prompt,
                              transform(query), "bracketed_string"))

    # Learn a strict order from consecutive relations and answer a new query.
    names = ("oak", "fern", "moss", "reed", "pine", "birch")
    for index in range(count):
        order = list(names)
        rng.shuffle(order)
        facts = "; ".join(f"{order[i]} comes before {order[i + 1]}" for i in range(len(order) - 1))
        left, right = rng.sample(names, 2)
        expected = "yes" if order.index(left) < order.index(right) else "no"
        prompt = (
            "User: These items are in one strict order. The facts below give consecutive "
            "items in that order; infer the full order using transitivity. Facts: "
            f"{facts}. Is {left} before {right}? Answer only yes or no.\nKAIN:"
        )
        tasks.append(EvalTask("relational_transfer", index, prompt, expected, "yes_no"))
    return tasks


def _normalize_answer(answer: str, answer_type: str) -> str:
    answer = answer.strip().splitlines()[0] if answer.strip() else ""
    if answer_type == "integer":
        match = re.search(r"(?<![\w.])-?\d+(?![\w.])", answer.replace(",", ""))
        return match.group(0) if match else ""
    if answer_type == "bracketed_string":
        match = re.search(r"\[([^\]]+)\]", answer)
        if match:
            return match.group(1).strip().lower()
        return ""
    if answer_type == "yes_no":
        match = re.search(r"\b(yes|no)\b", answer.lower())
        return match.group(1) if match else ""
    raise ValueError(f"unknown answer type: {answer_type}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(checkpoint: Path, report_dir: Path, seed: int, tasks_per_family: int) -> Path:
    checkpoint = checkpoint.expanduser().resolve()
    report_dir = report_dir.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if tasks_per_family < 1:
        raise ValueError("tasks_per_family must be at least 1")

    # The lock prevents an in-place trainer from changing the checkpoint during
    # loading. Evaluation itself only calls generate() and never trains or saves.
    with CheckpointLock(checkpoint):
        checkpoint_hash = _sha256(checkpoint)
        brain = AutonomousBrain.from_checkpoint(str(checkpoint))
        tasks = _symbolic_tasks(random.Random(seed), tasks_per_family)
        rows = []
        for task in tasks:
            raw = brain.generate(task.prompt, max_new_tokens=48, temperature=0.0,
                                 top_k=1, stop_at_eos=True)
            predicted = _normalize_answer(raw, task.answer_type)
            rows.append({
                **asdict(task),
                "raw_answer": raw,
                "predicted": predicted,
                "correct": predicted == task.expected,
            })

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["family"])].append(row)
    scores = {
        family: {
            "correct": sum(bool(row["correct"]) for row in family_rows),
            "total": len(family_rows),
            "accuracy": sum(bool(row["correct"]) for row in family_rows) / len(family_rows),
        }
        for family, family_rows in sorted(grouped.items())
    }
    timestamp = datetime.now(timezone.utc)
    report = {
        "benchmark": "kain_meta_learning_v1",
        "created_at_utc": timestamp.isoformat(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "seed": seed,
        "tasks_per_family": tasks_per_family,
        "scores": scores,
        "overall": {
            "correct": sum(bool(row["correct"]) for row in rows),
            "total": len(rows),
            "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
        },
        "limitations": [
            "Measures only three small symbolic task families.",
            "Does not establish broad learning ability, factual knowledge, or safe tool use.",
            "This is inference-only; it does not adapt model weights from examples.",
        ],
        "tasks": rows,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"meta_learning_{timestamp.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a read-only KAIN rule-learning evaluation.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--tasks-per-family", type=int, default=50)
    args = parser.parse_args()
    try:
        path = evaluate(args.checkpoint, args.report_dir, args.seed, args.tasks_per_family)
    except Exception as exc:
        parser.exit(1, f"Evaluation failed: {type(exc).__name__}: {exc}\n")
    print(f"Report saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
