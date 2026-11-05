"""Teaching and engineer orchestration entry point for KAIN_AI."""

from __future__ import annotations

# Edit once if you prefer; values in .env take precedence and are safer.
TEACHER_BASE_URL = ""  # Free OpenAI-compatible endpoint or local Ollama URL
TEACHER_API_KEY = ""  # Prefer TEACHER_API_KEY in .env; never print it.
TEACHER_MODEL = ""

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

from teacher.curriculum import CURRICULUM
from teacher.engineer import run_round as engineer_round
from teacher.lesson_writer import write_lesson
from teacher.practice_maker import make_practice
from teacher.quality_filter import filter_samples
from teacher.mix_real_data import mix_data
from teacher.teacher_client import TeacherClient, TeacherError, load_env
from teacher.examiner import STAGE_EXAMS, EXAM_QUESTIONS, classify_error, grade_by_teacher
from teacher.weakness_finder import find_weak_topics
from teacher.correction_writer import write_corrections


class MockTeacher:
    """Deterministic local stand-in so the demo needs no key or network."""
    def complete(self, prompt: str, temperature: float = 0.2) -> str:
        del temperature
        return f"Practice lesson: {prompt[:120]}\nExample: explain the idea in one small step.\nSummary: ask, reason, and check the result."


class PublicDataUnavailable(RuntimeError):
    """Raised when no non-synthetic public or local corpus was found."""


def _load_config(project: Path) -> dict:
    from common.config import load_config
    return load_config(project / "configs" / "teacher.yaml")


def _write_error(project: Path, message: str) -> None:
    reports = project / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    with (reports / "errors.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")


def _prepare_reports(project: Path, resume: bool) -> int:
    reports = project / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    baseline_path = reports / "baseline.json"
    if not resume or not baseline_path.exists():
        baseline = {"status": "not_evaluated", "score": None,
                    "reason": "No trained student checkpoint is available yet."}
        baseline_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    lessons = project / "data" / "lessons"
    lessons.mkdir(parents=True, exist_ok=True)
    curriculum_path = lessons / "curriculum.json"
    if not curriculum_path.exists() or not resume:
        curriculum = [{"stage": item.number, "name": item.name, "topics": list(item.topics), "score": 0}
                     for item in CURRICULUM]
        curriculum_path.write_text(json.dumps(curriculum, indent=2), encoding="utf-8")
    if resume:
        rounds = list(reports.glob("round_*.json"))
        return max((int(p.stem.split("_")[-1]) for p in rounds), default=0)
    return 0


def _student_exam(project: Path, client, stage_number: int) -> dict | None:
    """Have the configured teacher grade the student's fixed stage exam."""
    if not (project / "checkpoints" / "latest.pt").exists():
        return None
    from interface.app import reply
    wrong: list[dict[str, str]] = []
    graded: list[dict[str, object]] = []
    for topic, question in STAGE_EXAMS[stage_number]:
        answer = reply(question, project / "checkpoints")
        if answer.startswith("[mock mode]"):
            return None
        score = grade_by_teacher(client, question, answer)
        graded.append({"topic": topic, "question": question, "answer": answer, "score": score})
        if score < 80:
            wrong.append({"topic": topic, "question": question, "student_answer": answer,
                          "error_type": classify_error(topic, question, answer)})
    score = sum(float(item["score"]) for item in graded) / max(1, len(graded))
    result = {"stage": stage_number, "score": score, "passed": score >= 80, "answers": graded,
              "wrong_answers": wrong}
    reports = project / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "gap_report.json").write_text(json.dumps({"weak_topics": find_weak_topics(
        {item["topic"]: float(item["score"]) for item in graded}), "wrong_answers": wrong}, indent=2), encoding="utf-8")
    curriculum_path = project / "data" / "lessons" / "curriculum.json"
    if curriculum_path.exists():
        curriculum = json.loads(curriculum_path.read_text(encoding="utf-8"))
        for item in curriculum:
            if item.get("stage") == stage_number:
                item["score"] = score
                item["passed"] = score >= 80
        curriculum_path.write_text(json.dumps(curriculum, indent=2), encoding="utf-8")
    return result


def _grade_fixed_engineer_exam(project: Path, checkpoint: Path, grader) -> float:
    """Generate answers to the fixed exam and have the configured reviewer score them."""
    import torch
    from brain.generate import generate
    from brain.model import KainTransformer, ModelConfig, choose_device
    from brain.tokenizer import BPETokenizer

    device = choose_device()
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    config = ModelConfig(**state["config"])
    model = KainTransformer(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    tokenizer = BPETokenizer.load(project / "data" / "processed" / "tokenizer.json")
    scores = []
    for topic, question in EXAM_QUESTIONS:
        prefix = f"<|user|>{question}<|end|><|assistant|>"
        tokens = torch.tensor([tokenizer.encode(prefix)], dtype=torch.long, device=device)
        output = generate(model, tokens, max_new_tokens=80, temperature=0.2, top_k=5, top_p=0.95,
                          stop_token=tokenizer.special_to_id["<|end|>"])
        answer = tokenizer.decode(output[0].tolist()).split("<|assistant|>")[-1].split("<|end|>")[0]
        scores.append(grade_by_teacher(grader, question, answer))
    return sum(scores) / max(1, len(scores))


def _student_baseline(project: Path, client) -> None:
    checkpoint = project / "checkpoints" / "latest.pt"
    if not checkpoint.exists():
        return
    from interface.app import reply
    grades = []
    for topic, question in EXAM_QUESTIONS:
        answer = reply(question, project / "checkpoints")
        if answer.startswith("[mock mode]"):
            return
        grades.append({"topic": topic, "score": grade_by_teacher(client, question, answer)})
    stage_scores: dict[str, float] = {}
    for stage_number, questions in STAGE_EXAMS.items():
        stage_grades = []
        for topic, question in questions:
            answer = reply(question, project / "checkpoints")
            if answer.startswith("[mock mode]"):
                continue
            stage_grades.append(grade_by_teacher(client, question, answer))
        if stage_grades:
            stage_scores[str(stage_number)] = sum(stage_grades) / len(stage_grades)
    validation_loss = None
    try:
        from training.evaluate import evaluate
        data_dir = project / "data" / "processed"
        fixed_validation = data_dir / "fixed_val.bin"
        validation_loss = evaluate(checkpoint, fixed_validation if fixed_validation.exists() else data_dir / "val.bin")
    except Exception:
        pass
    baseline = {"status": "evaluated", "score": sum(row["score"] for row in grades) / len(grades),
                "validation_loss": validation_loss, "topic_scores": grades}
    (project / "reports" / "baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    if validation_loss is not None:
        best = project / "checkpoints" / "best.pt"
        if not best.exists():
            shutil.copy2(checkpoint, best)
        (project / "reports" / "best_metrics.json").write_text(
            json.dumps({"exam_score": baseline["score"], "validation_loss": validation_loss,
                        "stages": {key: {"exam_score": value, "validation_loss": validation_loss}
                                   for key, value in stage_scores.items()}}, indent=2), encoding="utf-8")


def _promote_student_best(project: Path, stage_number: int, exam_score: float | None,
                          validation_loss: float | None, margin: float) -> bool:
    """Keep a checkpoint only when both held-out exam and validation improve."""
    candidate = project / "checkpoints" / "latest.pt"
    best = project / "checkpoints" / "best.pt"
    metrics_path = project / "reports" / "best_metrics.json"
    if not candidate.exists() or exam_score is None or validation_loss is None:
        return False
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {"stages": {}}
    stages = metrics.setdefault("stages", {})
    previous = stages.get(str(stage_number))
    if previous is None:
        accepted = exam_score >= 80
    else:
        accepted = exam_score >= float(previous["exam_score"]) + margin and validation_loss < float(previous["validation_loss"])
    if accepted:
        best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, best)
        stages[str(stage_number)] = {"exam_score": exam_score, "validation_loss": validation_loss}
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return accepted


def run(args: argparse.Namespace) -> int:
    project = Path(__file__).resolve().parent
    reports = project / "reports"
    if args.rounds < 1 or args.max_hours <= 0 or args.max_api_calls < 1:
        print("Set rounds and API calls to at least 1, and max-hours to a positive number.")
        return 2
    if args.stage is not None and not 1 <= args.stage <= len(CURRICULUM):
        print("Stage must be a number from 1 to 9.")
        return 2
    completed_round = _prepare_reports(project, args.resume)
    if args.dry_run:
        data_teacher = MockTeacher()
        engineer_client = None
        config = {"max_synthetic_fraction": 0.5, "allow_training_on_outputs": True,
                  "max_experiments_per_round": 2, "target_exam_score": 80}
        print("Dry run: using the built-in mock teacher. No key or network is needed.")
    else:
        try:
            config = _load_config(project)
            env = load_env(str(project / ".env"))
            data_role = config["data_teacher"]
            # Use only the configured local open-weight Ollama teacher for training lessons.
            if args.mode in {"teach", "both"}:
                data_backend = data_role.get("backend", "ollama")
                if data_backend != "ollama" and not config.get("allow_training_on_outputs", False):
                    raise TeacherError("Training data from this teacher is disabled by configs/teacher.yaml license guard.")
                data_url = ((env.get("DATA_TEACHER_BASE_URL") or env.get("TEACHER_BASE_URL") or data_role.get("base_url", ""))
                            if data_backend != "ollama" else data_role.get("base_url", "http://localhost:11434"))
                data_model = ((env.get("DATA_TEACHER_MODEL") or env.get("TEACHER_MODEL") or data_role.get("model", ""))
                              if data_backend != "ollama" else data_role.get("model", ""))
                data_key = env.get("DATA_TEACHER_API_KEY") or env.get("TEACHER_API_KEY", "")
                data_teacher = TeacherClient(data_url, data_model, api_key=data_key, backend=data_backend,
                                             max_calls=min(args.max_api_calls, config.get("max_api_calls_per_run", 2000)),
                                             requests_per_minute=config.get("requests_per_minute", 10),
                                             max_cost=config.get("max_cost", 0.0),
                                             cost_per_1k_tokens=data_role.get("cost_per_1k_tokens"),
                                             free_tier_only=data_role.get("free_tier_only", True))
            else:
                data_teacher = MockTeacher()
            engineer_role = config.get("engineer", {})
            teacher_url = env.get("ENGINEER_BASE_URL") or env.get("TEACHER_BASE_URL") or engineer_role.get("base_url") or TEACHER_BASE_URL
            teacher_key = env.get("ENGINEER_API_KEY") or env.get("TEACHER_API_KEY") or TEACHER_API_KEY
            teacher_model = env.get("ENGINEER_MODEL") or env.get("TEACHER_MODEL") or engineer_role.get("model") or TEACHER_MODEL
            if args.mode in {"engineer", "both"}:
                print("Reminder: check the Engineer AI provider's terms before sending logs or results.")
                engineer_client = TeacherClient(teacher_url, teacher_model, teacher_key,
                                                backend=engineer_role.get("backend", "openai_compatible"),
                                                max_calls=min(args.max_api_calls, config.get("max_api_calls_per_run", 2000)),
                                                requests_per_minute=config.get("requests_per_minute", 10),
                                                max_cost=config.get("max_cost", 0.0),
                                                cost_per_1k_tokens=engineer_role.get("cost_per_1k_tokens"),
                                                free_tier_only=engineer_role.get("free_tier_only", True))
            else:
                engineer_client = None
        except (TeacherError, KeyError, OSError) as exc:
            _write_error(project, str(exc))
            print(f"Teaching could not start: {exc}")
            return 1

    data_teacher_backend = config.get("data_teacher", {}).get("backend", "ollama")
    if (not args.dry_run and args.mode in {"teach", "both"}
            and data_teacher_backend != "ollama" and not config.get("allow_training_on_outputs", False)):
        print("Training data creation is disabled. Set allow_training_on_outputs: true after checking the teacher model license.")
        return 1

    if not args.dry_run and args.mode in {"teach", "both"}:
        _student_baseline(project, data_teacher)

    start_time = time.monotonic()
    pause_after_round = False
    training_status = "not_trained"
    from safety.kill_switch import KillSwitch
    stop_switch = KillSwitch(project / "data" / "STOP")
    collected = []
    if not args.dry_run and args.mode in {"teach", "both"}:
        from teacher.collect_material import collect
        collected = collect(project / "data" / "raw", rows=100, allow_download=True)
        print(f"Collected or found {len(collected)} public/local source files.")
    round_count = min(args.rounds, max(1, int(args.max_hours * 60)))
    for index in range(1, round_count + 1):
        number = completed_round + index
        if stop_switch.is_active():
            print("Stop switch is active; no further teaching or experiment steps will run.")
            break
        if time.monotonic() - start_time >= args.max_hours * 3600:
            print("Time budget reached; stopping safely.")
            break
        if args.mode in {"teach", "both"}:
            if args.stage:
                stage = CURRICULUM[args.stage - 1]
            else:
                curriculum = json.loads((project / "data" / "lessons" / "curriculum.json").read_text(encoding="utf-8"))
                next_number = next((item["stage"] for item in curriculum if item.get("score", 0) < 80), 9)
                stage = CURRICULUM[next_number - 1]
            correction_dir = project / "data" / "lessons" / "corrections"
            correction_paths = []
            def grade_sample(sample: str) -> int:
                if args.dry_run:
                    return 5
                answer = data_teacher.complete("Grade this teaching sample from 1 to 5. Return only one digit.\n" + sample[:1500])
                try:
                    return int(next(char for char in answer if char.isdigit()))
                except (ValueError, StopIteration):
                    return 0
            gap_path = project / "reports" / "gap_report.json"
            if not args.dry_run and gap_path.exists():
                gap = json.loads(gap_path.read_text(encoding="utf-8"))
                correction_paths = write_corrections(data_teacher, gap.get("wrong_answers", []), correction_dir)
                for correction_path in correction_paths:
                    corrected = filter_samples([correction_path.read_text(encoding="utf-8")], grader=grade_sample)
                    if corrected:
                        correction_path.write_text(corrected[0], encoding="utf-8")
                    else:
                        correction_path.unlink(missing_ok=True)
            lesson = write_lesson(data_teacher, ", ".join(stage.topics))
            practice = make_practice(data_teacher, lesson, count=5)
            samples = filter_samples([lesson, practice], grader=grade_sample)
            lesson_dir = project / "data" / "lessons"
            (lesson_dir / f"stage_{stage.number}_round_{number}.txt").write_text("\n\n".join(samples), encoding="utf-8")
            if not samples:
                print(f"Round {number}: teacher output did not pass basic quality checks; nothing was added to training data.")
            elif args.dry_run:
                print("Dry-run: generated mock lesson preview only; no training data was collected or trained.")
            else:
                synthetic_public: list[str] = []
                real_public: list[str] = []
                for source_path in collected:
                    source_text = source_path.read_text(encoding="utf-8", errors="replace")
                    examples = [part.strip() for part in source_text.split("\n\n") if len(part.strip()) >= 20]
                    if source_path.name.startswith("tinystories_"):
                        synthetic_public.extend(examples)
                    else:
                        real_public.extend(examples)
                previous_corrections = [path.read_text(encoding="utf-8", errors="replace") for path in correction_paths if path.exists()]
                mixed = mix_data(real_public, synthetic_public + samples + previous_corrections,
                                 config.get("max_synthetic_fraction", 0.5))
                mixed_dir = project / "data" / "mixed"
                mixed_dir.mkdir(parents=True, exist_ok=True)
                (mixed_dir / "training.txt").write_text("\n\n".join(mixed), encoding="utf-8")
                try:
                    if not real_public:
                        raise PublicDataUnavailable("No public human-authored or local text was collected; synthetic-only training is blocked.")
                    from training.prepare_data import prepare
                    processed = project / "data" / "processed"
                    prepare(mixed_dir, processed, vocab_size=8192)
                    import torch
                    from brain.model import choose_device
                    device = choose_device()
                    if device.type == "cpu":
                        training_status = "paused_for_cloud_gpu"
                        pause_after_round = True
                        print("No CUDA or Intel XPU training device was detected. Training is paused until a cloud checkpoint is returned.")
                        print("Colab: open cloud/colab_train.ipynb, set REPO_URL, select Runtime > Change runtime type > T4 GPU, mount Drive, and run the cells. The notebook resumes from Drive checkpoints.")
                        print("Kaggle: open cloud/kaggle_train.ipynb, set REPO_URL, attach the processed data dataset, enable a GPU accelerator, run the cells, then save a notebook version to retain checkpoints.")
                        print("When checkpoints are available, place latest.pt in checkpoints/ and rerun with --resume.")
                    else:
                        from training.train import train as train_model
                        train_model(processed, project / "checkpoints", steps=50, batch_size=1, learning_rate=3e-4,
                                    block_size=256, width=384, layers=6, heads=6, vocab_size=8192,
                                    checkpoint_minutes=10, grad_accum_steps=8, warmup_steps=10,
                                    max_hours=max(0.0, args.max_hours - (time.monotonic() - start_time) / 3600))
                        training_status = "trained"
                except PublicDataUnavailable as exc:
                    training_status = "needs_public_data"
                    pause_after_round = True
                    print(f"Training is paused: {exc}")
                    print("Retry the public data collection or add licensed human text files under resources/ and rerun with --resume.")
                except Exception as exc:
                    training_status = "paused_for_cloud_gpu"
                    pause_after_round = True
                    _write_error(project, f"Training deferred: {type(exc).__name__}: {exc}")
                    print("Model training is paused because the local runtime is unavailable. Use the exact Colab or Kaggle steps above, then rerun with --resume.")
                    print("Colab: open cloud/colab_train.ipynb, set REPO_URL, select Runtime > Change runtime type > T4 GPU, mount Drive, and run the cells.")
                    print("Kaggle: open cloud/kaggle_train.ipynb, set REPO_URL, attach the processed data dataset, enable a GPU accelerator, run the cells, and save a notebook version.")
        advice = ""
        if args.mode in {"engineer", "both"} and engineer_client is not None:
            from teacher.engineer import observe, diagnose
            observed = observe(project)
            safe_log = re.sub(r"(?i)(bearer\s+|api[_-]?key\s*[=:]\s*)\S+", r"\1[REDACTED]", json.dumps(observed, ensure_ascii=False)[-8000:])
            safe_log = re.sub(r'(?i)("[^"\\]*(?:api[_-]?key|token|password|secret|authorization)[^"\\]*"\s*:\s*")[^"\\]*(")', r"\1[REDACTED]\2", safe_log)
            remaining_calls = max(0, args.max_api_calls - getattr(data_teacher, "calls", 0))
            engineer_client.max_calls = min(engineer_client.max_calls, remaining_calls)
            if remaining_calls:
                advice = engineer_client.complete(
                "You are the Engineer AI. Review these training logs, baseline, gaps, errors, and experiment history. "
                "Return JSON with keys diagnosis, change (object containing only lr), reason, and prediction. "
                "Propose one bounded learning-rate change only. "
                "Do not request secrets or propose changes to safety code.\n\n" + safe_log
                )
        report_path = engineer_round(
            project, number, dry_run=args.dry_run, engineer_advice=advice,
            improvement_margin=config.get("improvement_margin", 1.0),
            max_hours=max(0.0, args.max_hours - (time.monotonic() - start_time) / 3600),
            exam_grader=(lambda checkpoint: _grade_fixed_engineer_exam(project, checkpoint, engineer_client))
            if engineer_client is not None and not args.dry_run else None,
        ) if args.mode in {"engineer", "both"} else None
        exam_result = _student_exam(project, data_teacher, stage.number) if args.mode in {"teach", "both"} else None
        latest_train_loss = None
        train_log = reports / "train_log.csv"
        if train_log.exists() and (project / "checkpoints" / "latest.pt").exists():
            try:
                from training.evaluate import evaluate
                fixed_validation = project / "data" / "processed" / "fixed_val.bin"
                if not fixed_validation.exists():
                    fixed_validation = project / "data" / "processed" / "val.bin"
                latest_train_loss = evaluate(project / "checkpoints" / "latest.pt", fixed_validation)
            except Exception:
                latest_train_loss = None
        best_promoted = _promote_student_best(project, stage.number if args.mode in {"teach", "both"} else 0,
                                               exam_result.get("score") if exam_result else None,
                                               latest_train_loss, config.get("improvement_margin", 1.0))
        if exam_result:
            (reports / f"exam_stage_{stage.number}_round_{number}.json").write_text(json.dumps(exam_result, indent=2), encoding="utf-8")
        result = {"round": number, "mode": args.mode, "stage": stage.number if args.mode in {"teach", "both"} else None,
                  "student_status": training_status, "exam_score": exam_result.get("score") if exam_result else None,
                  "validation_loss": latest_train_loss, "best_checkpoint_promoted": best_promoted,
                  "teacher_calls": getattr(data_teacher, "calls", 0),
                  "engineer_report": str(report_path.relative_to(project)) if report_path else None}
        reports = project / "reports"
        (reports / f"round_{number}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        if report_path:
            print(report_path.read_text(encoding="utf-8"))
            if "Progress stalled for three rounds." in report_path.read_text(encoding="utf-8"):
                print("Progress has stalled for three rounds; the engineer stopped further experiments.")
                break
        print(f"Round {number} saved. Student status: {training_status}.")
        if pause_after_round:
            if training_status == "paused_for_cloud_gpu":
                print("This teaching session is paused. Return a cloud checkpoint, then rerun this command with --resume.")
            elif training_status == "needs_public_data":
                print("This teaching session is paused until a non-synthetic text corpus is available; then rerun with --resume.")
            break
        if args.mode in {"teach", "both"}:
            completed_curriculum = json.loads((project / "data" / "lessons" / "curriculum.json").read_text(encoding="utf-8"))
            if all(item.get("score", 0) >= config.get("target_exam_score", 80) for item in completed_curriculum):
                print("All curriculum stages reached the target exam score.")
                break
        total_calls = getattr(data_teacher, "calls", 0) + getattr(engineer_client, "calls", 0)
        if total_calls >= args.max_api_calls:
            print("API call budget reached; stopping safely.")
            break
    print("Teaching run finished. Check reports/ for the baseline, round summary, and Engineer report.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Teach the from-scratch student and run Engineer AI experiments.")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--max-hours", type=float, default=1)
    parser.add_argument("--max-api-calls", type=int, default=200)
    parser.add_argument("--stage", type=int)
    parser.add_argument("--mode", choices=("teach", "engineer", "both"), default="teach")
    parser.add_argument("--dry-run", action="store_true", help="Use local mock teacher; no key or network is needed.")
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    try:
        raise SystemExit(run(build_parser().parse_args()))
    except KeyboardInterrupt:
        print("Stop requested. The current round is stopping; completed reports are saved.")
        raise SystemExit(130)
    except Exception as exc:
        _write_error(Path(__file__).resolve().parent, f"{type(exc).__name__}: {exc}")
        print(f"A problem stopped the run: {type(exc).__name__}. Details are in reports/errors.log.")
        raise SystemExit(1)
