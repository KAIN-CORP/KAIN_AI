"""Engineer AI: observe training, diagnose, and safely log one experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any


def observe(project: Path) -> dict[str, Any]:
    """Read project reports and experiment history, tolerating missing files."""
    reports = project / "reports"
    result: dict[str, Any] = {"train_log": [], "exam": {}, "gap": {}, "errors": "", "experiments": [],
                              "repeated_outputs": [], "data_duplicates": 0}
    train_log = reports / "train_log.csv"
    if train_log.exists():
        with train_log.open(encoding="utf-8", newline="") as stream:
            result["train_log"] = list(csv.DictReader(stream))[-200:]
    for key, name in (("exam", "baseline.json"), ("gap", "gap_report.json")):
        path = reports / name
        if path.exists():
            try:
                result[key] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                result[key] = {"read_error": True}
    errors = reports / "errors.log"
    if errors.exists():
        result["errors"] = errors.read_text(encoding="utf-8", errors="replace")[-5000:]
    for exam_path in sorted(reports.glob("exam_stage_*.json"))[-3:]:
        try:
            exam = json.loads(exam_path.read_text(encoding="utf-8"))
            answers = [re.sub(r"\s+", " ", str(item.get("answer", "")).strip().casefold())
                       for item in exam.get("answers", [])]
            result["repeated_outputs"].extend(sorted({answer for answer in answers if answer and answers.count(answer) > 1}))
        except (OSError, json.JSONDecodeError):
            continue
    training_text = project / "data" / "mixed" / "training.txt"
    if training_text.exists():
        try:
            samples = [sample.strip().casefold() for sample in training_text.read_text(encoding="utf-8", errors="replace").split("\n\n") if sample.strip()]
            result["data_duplicates"] = len(samples) - len(set(samples))
        except OSError:
            pass
    history = project / "experiments" / "log.jsonl"
    if history.exists():
        for line in history.read_text(encoding="utf-8").splitlines():
            try:
                result["experiments"].append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return result


def diagnose(observations: dict[str, Any]) -> str:
    rows = observations.get("train_log", [])
    if observations.get("errors"):
        return "Recent training errors need review before another run."
    if not rows:
        if observations.get("repeated_outputs"):
            return "The held-out exam contains repeated answers; check the tokenizer and training examples."
        if observations.get("data_duplicates", 0):
            return f"The training corpus contains {observations['data_duplicates']} duplicate samples; deduplicate before training."
        return "There are no training records yet, so a model trend cannot be diagnosed."
    try:
        first, last = float(rows[0]["train_loss"]), float(rows[-1]["train_loss"])
        values = [float(row["train_loss"]) for row in rows[-20:]]
    except (KeyError, ValueError):
        return "Training log columns are incomplete; repair the log before experiments."
    if any(value != value for value in values):
        return "A NaN appeared in the recent training loss; stop training and inspect the data."
    if values and max(values) > max(1.0, min(values) * 3):
        return "Training loss spiked; check the learning rate and recent data batches."
    try:
        train_loss, val_loss = float(rows[-1]["train_loss"]), float(rows[-1]["val_loss"])
        if val_loss > train_loss * 1.5 and val_loss - train_loss > 0.5:
            return "Validation loss is much higher than training loss; the student may be memorizing. Add varied human text and use early stopping."
    except (KeyError, ValueError):
        pass
    if observations.get("repeated_outputs"):
        return "The held-out exam contains repeated answers; inspect the tokenizer and the latest lesson mix."
    if observations.get("data_duplicates", 0):
        return f"The training corpus contains {observations['data_duplicates']} duplicate samples; deduplicate before training."
    if abs(first - last) < max(0.01, abs(first) * 0.01):
        return "Training loss appears stalled; a learning-rate experiment may help."
    return f"Training loss changed from {first:.3f} to {last:.3f}; inspect validation and exam results before changing settings."


def _flat_config(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\s*(lr|batch_size|grad_accumulation_steps|warmup_steps)\s*:\s*([0-9.eE+-]+)", line)
        if match:
            values[match.group(1)] = float(match.group(2))
    return values


def stalled_for_three_rounds(history: list[dict[str, Any]]) -> bool:
    completed = [entry for entry in history if entry.get("decision") in {"accepted", "rejected"}]
    return len(completed) >= 3 and all(entry.get("decision") == "rejected" for entry in completed[-3:])


def _advised_lr(advice: str, current: float) -> tuple[float, str]:
    """Accept only a bounded learning-rate suggestion from Engineer AI JSON."""
    try:
        start = advice.index("{")
        end = advice.rindex("}") + 1
        data = json.loads(advice[start:end])
        proposed = data.get("change", {}).get("lr")
        reason = str(data.get("reason", "Engineer AI suggested one learning-rate trial."))[:500]
        if isinstance(proposed, (int, float)) and 1e-6 <= proposed <= 1e-2 and proposed != current:
            return float(proposed), reason
    except (ValueError, json.JSONDecodeError, AttributeError):
        pass
    return current * 0.5, "Test a learning rate half as large because the loss trend needs a controlled comparison."


def _short_experiment(project: Path, folder: Path, learning_rate: float,
                      margin: float, max_hours: float = 0.25,
                      exam_grader=None) -> tuple[dict[str, Any], str]:
    """Train five steps in the experiment folder and compare fixed validation/exam data."""
    latest_checkpoint = project / "checkpoints" / "latest.pt"
    best_checkpoint = project / "checkpoints" / "best.pt"
    data_dir = project / "data" / "processed"
    train_path = data_dir / "train.bin"
    val_path = data_dir / "fixed_val.bin"
    if not val_path.exists():
        val_path = data_dir / "val.bin"
    tokenizer_path = data_dir / "tokenizer.json"
    if not all(path.exists() for path in (latest_checkpoint, train_path, val_path, tokenizer_path)):
        raise FileNotFoundError("A latest checkpoint, fixed validation set, and tokenizer are required.")
    import torch
    from training.evaluate import evaluate, evaluate_fixed_exam
    from training.train import train
    if not best_checkpoint.exists():
        shutil.copy2(latest_checkpoint, best_checkpoint)
    checkpoint = best_checkpoint
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    before_val = evaluate(checkpoint, val_path)
    before_exam = exam_grader(checkpoint) if exam_grader else None
    before_exam_loss = evaluate_fixed_exam(checkpoint, tokenizer_path) if exam_grader is None else None
    experiment_checkpoints = folder / "checkpoints"
    experiment_checkpoints.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, experiment_checkpoints / "latest.pt")
    target_steps = int(state.get("step", 0)) + 5
    train(data_dir, experiment_checkpoints, steps=target_steps, batch_size=1,
          learning_rate=learning_rate, block_size=int(config["block_size"]),
          width=int(config["n_embd"]), layers=int(config["n_layer"]),
          heads=int(config["n_head"]), vocab_size=int(config["vocab_size"]),
          checkpoint_minutes=0, grad_accum_steps=1, warmup_steps=1, max_hours=max_hours)
    candidate = experiment_checkpoints / "latest.pt"
    after_val = evaluate(candidate, val_path)
    if exam_grader:
        after_score = exam_grader(candidate)
        before_score = float(before_exam)
        after_exam = None
    else:
        after_exam = evaluate_fixed_exam(candidate, tokenizer_path)
        before_score = 100.0 / (1.0 + max(0.0, float(before_exam_loss)))
        after_score = 100.0 / (1.0 + max(0.0, after_exam))
    accepted = after_val < before_val and after_score >= before_score + margin
    if accepted:
        shutil.copy2(candidate, best_checkpoint)
        shutil.copy2(candidate, latest_checkpoint)
    else:
        shutil.copy2(best_checkpoint, latest_checkpoint)
    details = {"before_validation_loss": before_val, "after_validation_loss": after_val,
               "before_exam_score": before_score, "after_exam_score": after_score,
               "before_exam_loss": before_exam_loss, "after_exam_loss": after_exam,
               "accepted": accepted}
    return details, "accepted" if accepted else "rejected"


def run_round(project: Path, round_number: int, dry_run: bool = False, engineer_advice: str = "",
              improvement_margin: float = 1.0, max_hours: float = 0.25,
              exam_grader=None) -> Path:
    """Create an auditable experiment record; dry-run never mutates training config."""
    experiments = project / "experiments"
    reports = project / "reports"
    experiments.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    observations = observe(project)
    diagnosis = diagnose(observations)
    history = observations["experiments"]
    if stalled_for_three_rounds(history):
        tried = "\n".join(f"- {entry.get('change')}: {entry.get('reason')}" for entry in history[-3:])
        report = reports / f"engineer_round_{round_number}.md"
        report.write_text(
            f"# Engineer report: round {round_number}\n\nProgress stalled for three rounds.\n\n"
            f"## What I saw\n{diagnosis}\n\n## Experiments already tried\n{tried}\n\n"
            "## Next step\nReview the fixed validation data, training examples, and model setup before restarting experiments.\n",
            encoding="utf-8",
        )
        return report
    config_values = _flat_config(project / "configs" / "training.yaml")
    current_lr = config_values.get("lr", 3e-4)
    proposed_lr, reason = _advised_lr(engineer_advice, current_lr)
    change = f"lr {current_lr:g} -> {proposed_lr:g}"
    rejected_changes = {entry.get("change") for entry in history if entry.get("decision") == "rejected"}
    if change in rejected_changes:
        proposed_lr = current_lr
        change = "no new change"
        reason = "The same learning-rate experiment was rejected before; do not repeat it."
    exp_ids = [int(path.name.split("_")[-1]) for path in experiments.glob("exp_*") if path.name.split("_")[-1].isdigit()]
    exp_id = max(exp_ids, default=0) + 1
    folder = experiments / f"exp_{exp_id}"
    folder.mkdir()
    config_path = project / "configs" / "training.yaml"
    backup = folder / "training.yaml"
    if config_path.exists():
        shutil.copy2(config_path, backup)
    before = {"diagnosis": diagnosis, "train_rows": len(observations["train_log"])}
    after: dict[str, Any] = {"status": "mock_only" if dry_run else "not_run"}
    decision = "deferred"
    try:
        if dry_run:
            after["reason"] = "Dry-run uses the mock teacher and never changes a training setting."
        elif change == "no new change":
            after["reason"] = reason
        else:
            details, decision = _short_experiment(project, folder, proposed_lr, improvement_margin, max_hours, exam_grader)
            before.update({key: value for key, value in details.items() if key.startswith("before_")})
            after.update({key: value for key, value in details.items() if key.startswith("after_")})
            if decision == "accepted" and config_path.exists():
                updated = re.sub(r"(?m)^(\s*lr\s*:\s*)[^\r\n]+$", rf"\g<1>{proposed_lr:g}",
                                 config_path.read_text(encoding="utf-8"))
                config_path.write_text(updated, encoding="utf-8")
            else:
                after["reason"] = "The same fixed validation and exam did not improve enough; the original checkpoint remains best."
    except Exception as exc:
        decision = "deferred"
        after.update({"status": "deferred", "reason": f"Short experiment could not run ({type(exc).__name__})."})
    record = {"id": exp_id, "round": round_number, "change": change, "reason": reason,
              "before": before, "after": after, "decision": decision, "time": time.time()}
    (folder / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if engineer_advice:
        (folder / "engineer_advice.txt").write_text(engineer_advice, encoding="utf-8")
    with (experiments / "log.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    report = reports / f"engineer_round_{round_number}.md"
    report.write_text(
        f"# Engineer report: round {round_number}\n\n"
        f"## What I saw\n{diagnosis}\n\n"
        f"## Proposed change\n{change}: {reason}\n\n"
        + (f"## Engineer AI review\n{engineer_advice.strip()}\n\n" if engineer_advice else "")
        + f"## What changed and what improved\nExperiment decision: {decision}. Results: {json.dumps(after, sort_keys=True)}.\n\n"
        + "## Next step\nRestore the training runtime, run a short experiment against the same validation data, and accept it only if it beats the current best by the configured margin.\n",
        encoding="utf-8",
    )
    return report

