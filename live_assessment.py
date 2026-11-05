"""Human-supervised, real-time assessment scaffold for KAIN.

Examples (Windows):
    .\\venv\\Scripts\\python.exe live_assessment.py --mode chat
    .\\venv\\Scripts\\python.exe live_assessment.py --mode devices
    .\\venv\\Scripts\\python.exe live_assessment.py --mode desktop

Peripheral checks verify hardware only. They do not send camera/audio data to the
current text-only Brain. Desktop control is deliberately not automated here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from contextlib import nullcontext

from core import AutonomousBrain
from dotenv import load_dotenv
from training_lock import CheckpointBusyError, CheckpointLock
from safety.mock_boundary import block_real_device_access

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _configured_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


DEFAULT_CHECKPOINT = _configured_path(os.getenv("BRAIN_CHECKPOINT", "kain_checkpoint.pt"))
DEFAULT_MASTERY_LEDGER = _configured_path(os.getenv("MASTERY_LEDGER", "mastery_assessments.jsonl"))


def ask_permission(action: str) -> bool:
    answer = input(f"Allow this one-time action: {action}? [y/N] ").strip().lower()
    return answer in {"y", "yes"}


def stable_checkpoint_path(checkpoint: Path) -> Path:
    configured = os.getenv("STABLE_CHECKPOINT")
    if configured:
        return _configured_path(configured)
    return checkpoint.with_name(f"{checkpoint.stem}.stable{checkpoint.suffix}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_stable_checkpoint(checkpoint: Path, expected_hash: str | None = None) -> Path:
    """Atomically snapshot a checkpoint after a human-rated passing mastery exam."""
    checkpoint = checkpoint.resolve()
    stable = stable_checkpoint_path(checkpoint).resolve()
    if checkpoint == stable:
        raise ValueError("stable checkpoint path must differ from the active checkpoint")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"active checkpoint not found: {checkpoint}")
    source_hash = _sha256(checkpoint)
    if expected_hash is not None and source_hash != expected_hash:
        raise ValueError("active checkpoint changed after the assessment loaded it; stable snapshot was not updated")
    stable.parent.mkdir(parents=True, exist_ok=True)
    temporary = stable.with_name(stable.name + ".tmp")
    try:
        shutil.copy2(checkpoint, temporary)
        if _sha256(checkpoint) != _sha256(temporary) or (
            expected_hash is not None and _sha256(temporary) != expected_hash
        ):
            raise IOError("stable checkpoint copy failed SHA-256 verification")
        os.replace(temporary, stable)
    finally:
        temporary.unlink(missing_ok=True)
    return stable


def restore_stable_checkpoint(checkpoint: Path) -> tuple[Path, Path | None]:
    """Restore the last stable checkpoint, preserving the current file first."""
    checkpoint = checkpoint.resolve()
    stable = stable_checkpoint_path(checkpoint).resolve()
    if checkpoint == stable:
        raise ValueError("stable checkpoint path must differ from the active checkpoint")
    if not stable.is_file():
        raise FileNotFoundError(f"stable checkpoint not found: {stable}")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if checkpoint.is_file():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = checkpoint.with_name(f"{checkpoint.stem}.pre-rollback-{stamp}{checkpoint.suffix}")
        shutil.copy2(checkpoint, backup)
        if _sha256(checkpoint) != _sha256(backup):
            backup.unlink(missing_ok=True)
            raise IOError("pre-rollback backup failed SHA-256 verification; active checkpoint was not replaced")
    temporary = checkpoint.with_name(checkpoint.name + ".rollback.tmp")
    try:
        shutil.copy2(stable, temporary)
        if _sha256(stable) != _sha256(temporary):
            raise IOError("rollback copy failed SHA-256 verification")
        os.replace(temporary, checkpoint)
    finally:
        temporary.unlink(missing_ok=True)
    return checkpoint, backup


def run_camera_check() -> None:
    if block_real_device_access("camera preview"):
        return
    try:
        import cv2
    except ImportError:
        print("Camera preview unavailable: install opencv-python in this environment.")
        return
    if not ask_permission("open the default camera and show a live preview (no image is saved)"):
        print("Camera check skipped.")
        return

    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            print("Could not open camera 0. Check OS camera permissions and connection.")
            return
        print("Live camera preview is open. Press Q or Esc in the preview to close it.")
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera stopped returning frames.")
                break
            cv2.imshow("KAIN camera hardware check (Q/Esc to close)", frame)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print("Camera hardware check finished. The Brain did not interpret the video.")


def run_audio_checks() -> None:
    if block_real_device_access("microphone and speaker checks"):
        return
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError:
        print("Audio checks unavailable: install sounddevice and numpy in this environment.")
        return

    sample_rate = 16_000
    seconds = 3
    if ask_permission(f"record {seconds} seconds from the default microphone (audio is not saved)"):
        try:
            input("Press Enter when ready to record, or Ctrl+C to cancel: ")
            audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
            sd.wait()
            rms = float(np.sqrt(np.mean(np.square(audio))))
            print(f"Microphone recording completed; signal RMS: {rms:.5f}.")
            print("This checks microphone activity only; the Brain did not hear or transcribe it.")
        except Exception as exc:
            print(f"Microphone check failed: {type(exc).__name__}: {exc}")
    else:
        print("Microphone check skipped.")

    if ask_permission("play a short 440 Hz test tone through the default speaker/headphones"):
        try:
            duration = 0.6
            times = np.arange(int(sample_rate * duration), dtype=np.float32) / sample_rate
            tone = (0.12 * np.sin(2 * math.pi * 440 * times)).astype(np.float32)
            sd.play(tone, sample_rate)
            sd.wait()
            print("Speaker test tone finished. Confirm whether you heard it.")
        except Exception as exc:
            print(f"Speaker check failed: {type(exc).__name__}: {exc}")
    else:
        print("Speaker check skipped.")


def append_result(path: Path, prompt: str, answer: str, passed: bool, notes: str) -> None:
    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prompt": prompt,
        "brain_response": answer,
        "human_pass": passed,
        "notes": notes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def teach_chat_correction(brain: AutonomousBrain, checkpoint: Path, question: str, correction: str):
    """Train one parent-approved prompt/answer pair and persist it atomically."""
    example = f"Parent-provided example:\nUser: {question.strip()}\nKAIN: {correction.strip()}\n"
    report = brain.feed_text(example, domain="human-correction")
    if report.steps < 1:
        raise RuntimeError(
            "the correction produced no successful optimizer update; checkpoint was not saved"
        )
    brain.save_checkpoint(str(checkpoint))
    return report


def run_chat(checkpoint: Path, results_path: Path, max_new_tokens: int,
             teach_corrections: bool = False) -> None:
    if checkpoint.exists():
        brain = AutonomousBrain.from_checkpoint(str(checkpoint))
        print(f"Loaded checkpoint: {checkpoint}")
    else:
        brain = AutonomousBrain()
        print("No trained checkpoint found; this is a randomly initialized Brain.")
        print("Train first if you want to assess learned behavior.")
    print(f"Checkpoint exposure: {brain.tokens_seen:,} training-token presentations across "
          f"{brain.global_step:,} optimizer updates; replay domains: {brain.replay.domains()}.")
    if brain.tokens_seen < 100_000:
        print("WARNING: this is an immature from-scratch checkpoint. Expect incoherent replies; "
              "loading weights does not mean KAIN can converse yet.")
    print(f"Device: {brain.device}. Type /quit to end the session.")
    print("Try unseen questions or practical tasks. This session does not train the Brain.")

    history = ""
    while True:
        question = input("You: ").strip()
        if question.lower() in {"/quit", "/exit"}:
            break
        if not question:
            continue

        prior_history = history
        prompt = f"{history}User: {question}\nKAIN:"
        answer = brain.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.7, top_k=40).strip()
        print(f"KAIN: {answer}\n")
        history = f"{prompt} {answer}\n"
        max_chars = max(500, brain.model.config.block_size * 4)
        history = history[-max_chars:]

        rating = input("Did it meet your goal? [y/N/skip] ").strip().lower()
        if rating in {"y", "yes", "n", "no"}:
            notes = input("Notes (optional): ").strip()
            append_result(results_path, question, answer, rating in {"y", "yes"}, notes)
            print(f"Assessment saved to {results_path}\n")
        if rating in {"n", "no"} and teach_corrections:
            correction = input("Parent: type the answer KAIN should have given (blank to skip): ").strip()
            if correction and ask_permission("train on this correction and save the Brain checkpoint"):
                try:
                    report = teach_chat_correction(brain, checkpoint, question, correction)
                    print(f"Correction trained: {report.tokens:,} tokens, {report.steps} optimizer updates; "
                          f"checkpoint saved to {checkpoint}.")
                    retake_prompt = f"{prior_history}User: {question}\nKAIN:"
                    retake = brain.generate(retake_prompt, max_new_tokens=max_new_tokens,
                                             temperature=0.2, top_k=20).strip()
                    print(f"KAIN retake: {retake}")
                    retake_rating = input("Did the immediate retake meet your goal? [y/N] ").strip().lower()
                    if retake_rating in {"y", "yes", "n", "no"}:
                        retake_notes = input("Retake notes (optional): ").strip()
                        append_result(results_path, f"retake after human correction: {question}", retake,
                                      retake_rating in {"y", "yes"}, retake_notes)
                        print("Retake rating saved. This immediate retest does not prove transfer to new questions.\n")
                    history = f"{prior_history}User: {question}\nKAIN: {correction}\n"
                except Exception as exc:
                    print(f"Could not train/save the correction: {type(exc).__name__}: {exc}")


def _mastery_task_answer(brain: Any, question: str, max_new_tokens: int) -> str:
    """Answer one independent task using the same dialogue format used in training."""
    prompt = f"User: {question.strip()}\nKAIN:"
    answer = brain.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.2,
        top_k=20,
        stop_at_eos=True,
    ).strip()
    for stop_tag in ("\n", "User:", "Tutor:"):
        if stop_tag in answer:
            answer = answer.split(stop_tag, 1)[0].strip()
    return answer


def run_mastery_assessment(
    checkpoint: Path,
    ledger_path: Path,
    subject_name: str,
    max_new_tokens: int,
) -> None:
    """Run a five-task parent-authored exam for the subject's current phase."""
    from tutor_bridge import MAX_PHASE, PHASE_NAMES

    try:
        state = json.loads((ROOT / "tutor_state.json").read_text(encoding="utf-8"))
        subject_state = state.get("subjects", {}).get(subject_name)
        if not isinstance(subject_state, dict):
            print(f"No saved Tutor Bridge state for '{subject_name}'. Start the tutor first.")
            return
        phase = int(subject_state.get("phase", 0))
        exposure = int(subject_state.get("lessons_in_phase", 0))
    except (OSError, ValueError, TypeError) as exc:
        print(f"Could not read Tutor Bridge progress: {exc}")
        return

    try:
        required_exposure = int(os.getenv("LESSONS_PER_PHASE", "25"))
    except ValueError:
        required_exposure = 25
    if exposure < required_exposure:
        print(f"Assessment not ready: {subject_name}, phase {phase} has {exposure}/{required_exposure} lessons.")
        print("Keep teaching before running the phase mastery assessment.")
        return
    if phase >= MAX_PHASE:
        print("This subject is already at the final curriculum phase.")
        return

    if phase == 4:
        print("FOUNDATION GATE: before advanced lessons unlock, personally verify all basics:")
        print("  - voice input is transcribed correctly and spoken answers are understandable (--mode voice)")
        print("  - reads and writes everyday words/sentences (--mode chat)")
        print("  - identifies the colors/shapes supported by its current vision branch (--mode vision)")
        verified = input("Have you verified every item above successfully? [y/N] ").strip().lower()
        if verified not in {"y", "yes"}:
            print("Foundation gate not signed off; advanced lessons remain locked.")
            return

    evaluated_checkpoint_hash = _sha256(checkpoint) if checkpoint.is_file() else None
    if checkpoint.exists():
        brain = AutonomousBrain.from_checkpoint(str(checkpoint))
        if _sha256(checkpoint) != evaluated_checkpoint_hash:
            print("Checkpoint changed while it was loading; assessment cancelled.")
            return
        print(f"Loaded Brain checkpoint: {checkpoint}")
    else:
        brain = AutonomousBrain()
        print("No trained Brain checkpoint found; this exam will likely expose untrained behavior.")
    print(f"Human-rated mastery assessment: {subject_name}, phase {phase} ({PHASE_NAMES[phase]}).")
    print("Create five fresh tasks that test useful application, not copied lesson wording.")
    print("Each task is independent. Grade only KAIN's answer to that task.")

    items = []
    for index in range(1, 6):
        question = input(f"Task {index}/5 (or /quit): ").strip()
        if question.lower() in {"/quit", "/exit"}:
            print("Assessment cancelled; no mastery record written.")
            return
        if not question:
            print("Tasks cannot be empty; assessment cancelled.")
            return
        answer = _mastery_task_answer(brain, question, max_new_tokens)
        print(f"KAIN: {answer}")
        rating = input("Did KAIN correctly complete this task? [y/N] ").strip().lower()
        passed = rating in {"y", "yes"}
        items.append({"task": question, "answer": answer, "human_pass": passed})

    score = sum(item["human_pass"] for item in items) / len(items)
    passed_exam = score >= 0.8
    stable_path = stable_checkpoint_path(checkpoint)
    stable_saved = False
    if passed_exam:
        try:
            stable_path = save_stable_checkpoint(checkpoint, expected_hash=evaluated_checkpoint_hash)
            stable_saved = True
            print(f"Saved human-verified stable checkpoint: {stable_path}")
        except (OSError, ValueError) as exc:
            print(f"Could not save a stable checkpoint: {exc}")
    record = {
        "assessment_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "subject": subject_name,
        "phase": phase,
        "score": score,
        "passed": passed_exam,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": evaluated_checkpoint_hash,
        "stable_checkpoint_path": str(stable_path.resolve()),
        "stable_checkpoint_saved": stable_saved,
        "items": items,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Score: {score:.0%} ({sum(item['human_pass'] for item in items)}/5). "
          f"{'Passed' if passed_exam else 'Not passed'}.")
    if passed_exam:
        print("Mastery record saved. Tutor Bridge will advance this subject after it reads the assessment ledger.")
    else:
        print("Mastery record saved. Continue teaching and assess again when ready.")
        if stable_path.is_file() and ask_permission(
            f"restore {checkpoint} from the last human-verified stable checkpoint {stable_path}"
        ):
            try:
                restored, backup = restore_stable_checkpoint(checkpoint)
                print(f"Restored stable checkpoint to {restored}.")
                if backup:
                    print(f"Previous checkpoint preserved at {backup}.")
            except (OSError, ValueError) as exc:
                print(f"Rollback failed; the current checkpoint was not replaced: {exc}")
        elif stable_path.is_file():
            print("Rollback skipped; no checkpoint was changed.")


def run_skill_assessment(
    checkpoint: Path,
    ledger_path: Path,
    skill_name: str,
    max_new_tokens: int,
) -> None:
    """Record a parent-authored, task-based check for any named skill.

    This is independent of Tutor phase promotion. The evaluator must author
    fresh tasks and rate the Brain's response; a text answer does not prove
    physical or real-world execution.
    """
    skill_name = " ".join(skill_name.split())
    if not skill_name or len(skill_name) > 200:
        print("Provide a skill name between 1 and 200 characters.")
        return
    checkpoint_hash = _sha256(checkpoint) if checkpoint.is_file() else None
    if checkpoint_hash:
        brain = AutonomousBrain.from_checkpoint(str(checkpoint))
        if _sha256(checkpoint) != checkpoint_hash:
            print("Checkpoint changed while it was loading; assessment cancelled.")
            return
        print(f"Loaded Brain checkpoint: {checkpoint}")
    else:
        brain = AutonomousBrain()
        print("No trained Brain checkpoint found; this check will likely expose untrained behavior.")

    print(f"Skill assessment: {skill_name}")
    print("Write five fresh tasks. For practical skills, observe the real task yourself;")
    print("a text response alone cannot prove that KAIN can perform it.")
    items = []
    for index in range(1, 6):
        task = input(f"Task {index}/5 (or /quit): ").strip()
        if task.lower() in {"/quit", "/exit"}:
            print("Assessment cancelled; no result was written.")
            return
        if not task:
            print("Tasks cannot be empty; assessment cancelled.")
            return
        prompt = (f"Skill being assessed: {skill_name}\n"
                  f"Complete this task as accurately and safely as possible: {task}\nKAIN:")
        answer = brain.generate(prompt, max_new_tokens=max_new_tokens,
                                temperature=0.2, top_k=20).strip()
        print(f"KAIN: {answer}")
        rating = input("Did KAIN correctly meet the task goal? [y/N] ").strip().lower()
        items.append({"task": task, "answer": answer,
                      "human_pass": rating in {"y", "yes"}})

    score = sum(item["human_pass"] for item in items) / len(items)
    record = {
        "assessment_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "skill": skill_name,
        "score": score,
        "passed": score >= 0.8,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "assessment_scope": "human-rated responses to five parent-authored tasks; no automatic phase promotion",
        "items": items,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Score: {score:.0%} ({sum(item['human_pass'] for item in items)}/5). "
          f"{'Passed this check' if record['passed'] else 'Not passed'}. "
          f"Result saved to {ledger_path}; this does not certify real-world mastery.")


def run_rollback(checkpoint: Path) -> None:
    """Offer an explicit rollback outside a failed mastery exam."""
    stable = stable_checkpoint_path(checkpoint)
    if not stable.is_file():
        print(f"No stable checkpoint exists at {stable}. Pass a mastery assessment first.")
        return
    if not ask_permission(f"replace {checkpoint} with the human-verified checkpoint {stable}"):
        print("Rollback cancelled; no checkpoint was changed.")
        return
    try:
        restored, backup = restore_stable_checkpoint(checkpoint)
        print(f"Restored {restored} from {stable}.")
        if backup:
            print(f"Previous checkpoint preserved at {backup}.")
    except (OSError, ValueError) as exc:
        print(f"Rollback failed; the current checkpoint was not replaced: {exc}")


def run_coding_assessment(
    checkpoint: Path,
    results_path: Path,
    max_new_tokens: int,
    teach_corrections: bool = False,
) -> None:
    """Score fixed tasks, with an optional human-approved teach-and-retest loop."""
    from coding_assessment import TASKS, score_solution, score_transfer

    if checkpoint.exists():
        brain = AutonomousBrain.from_checkpoint(str(checkpoint))
        print(f"Loaded Brain checkpoint: {checkpoint}")
    else:
        brain = AutonomousBrain()
        print("No trained Brain checkpoint found; exercises will show its current untrained behavior.")
    print("KAIN's code is evaluated by a restricted interpreter, not executed as normal Python.")
    print("Only pure functions using arithmetic, conditions, bounded for-loops, and safe built-ins are supported.")

    results_path.parent.mkdir(parents=True, exist_ok=True)
    initial_passed = 0
    final_passed = 0
    with results_path.open("a", encoding="utf-8") as stream:
        for task in TASKS:
            prompt = ("Programming exercise. " + task.prompt + "\n"
                      f"Return exactly one Python function named {task.name}. Do not use imports, "
                      "attributes, file access, network access, or input/output.")
            answer = brain.generate(f"User task: {prompt}\nKAIN:", max_new_tokens=max_new_tokens,
                                    temperature=0.2, top_k=20).strip()
            # A blank/random tokenizer can emit control characters or invalid
            # Unicode. Keep the terminal and JSONL assessment readable.
            answer = "".join(char if char in "\n\t" or 32 <= ord(char) < 127 else " "
                             for char in answer)[:8_000]
            core_passed, core_report = score_solution(answer, task)
            transfer_passed, transfer_report = score_transfer(answer, task)
            passed = core_passed and transfer_passed
            report = f"core: {core_report}; transfer: {transfer_report}"
            initial_passed += int(passed)
            retake_answer = None
            retake_passed = passed
            retake_core_passed = core_passed
            retake_transfer_passed = transfer_passed
            teaching_report = None
            print(f"\nTask: {task.prompt}\nKAIN:\n{answer}\nResult: "
                  f"{'PASS' if passed else 'FAIL'} — {report}")

            if not passed and teach_corrections and ask_permission(
                    "teach KAIN a human-provided correction for this failed task, then save and retest"):
                print("Enter the complete correct function. Submit an empty line to finish; blank immediately cancels.")
                lines = []
                while True:
                    line = input("code> ")
                    if not line:
                        break
                    lines.append(line)
                reference = "\n".join(lines).strip()
                if reference:
                    correction_core_passed, correction_core_report = score_solution(reference, task)
                    correction_transfer_passed, correction_transfer_report = score_transfer(reference, task)
                    correction_passed = correction_core_passed and correction_transfer_passed
                    correction_report = (f"core: {correction_core_report}; "
                                         f"transfer: {correction_transfer_report}")
                else:
                    correction_passed, correction_report = False, "no code supplied"
                if not correction_passed:
                    print(f"Correction was not taught: it must pass the restricted tests ({correction_report}).")
                    teaching_report = f"rejected: {correction_report}"
                elif not ask_permission("train on this verified code example and persist the updated Brain checkpoint"):
                    print("Correction not taught; Brain and checkpoint left unchanged by this correction.")
                    teaching_report = "human declined training"
                else:
                    explanation = input("Explain why the solution works (optional): ").strip()
                    lesson = (
                        "=== HUMAN-VERIFIED CODING LESSON ===\n"
                        f"Task: {task.prompt}\n"
                        f"Correct solution:\n{reference}\n"
                        f"Reasoning: {explanation or 'Follow the function contract and return the required result.'}\n"
                        "This example was checked against core and unseen transfer tests.\n"
                        "=== END CODING LESSON ===\n"
                    )
                    try:
                        feed_report = brain.feed_text(lesson, domain="coding-corrections")
                        if feed_report.steps < 1:
                            print("No optimizer step occurred; updated checkpoint was not saved.")
                            teaching_report = "no optimizer step; checkpoint not saved"
                        else:
                            brain.save_checkpoint(str(checkpoint))
                            retake_prompt = ("Programming exercise. " + task.prompt + "\n"
                                             f"Return exactly one Python function named {task.name}. "
                                             "Use only the supported safe syntax.")
                            retake_answer = brain.generate(
                                f"User task: {retake_prompt}\nKAIN:", max_new_tokens=max_new_tokens,
                                temperature=0.0, top_k=1,
                            ).strip()
                            retake_answer = "".join(
                                char if char in "\n\t" or 32 <= ord(char) < 127 else " "
                                for char in retake_answer
                            )[:8_000]
                            retake_core_passed, retake_core_report = score_solution(retake_answer, task)
                            retake_transfer_passed, retake_transfer_report = score_transfer(retake_answer, task)
                            retake_passed = retake_core_passed and retake_transfer_passed
                            retake_report = (f"core: {retake_core_report}; "
                                             f"transfer: {retake_transfer_report}")
                            teaching_report = f"trained {feed_report.steps} step(s); retest: {retake_report}"
                            print(f"Retest after teaching: {'PASS' if retake_passed else 'FAIL'} — {retake_report}")
                    except Exception as exc:
                        teaching_report = f"training error: {type(exc).__name__}: {exc}"
                        print(f"Correction training failed: {type(exc).__name__}: {exc}")
            final_passed += int(retake_passed)
            stream.write(json.dumps({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "mode": "coding",
                "task": task.prompt,
                "generated_code": answer,
                "automated_pass": passed,
                "test_report": report,
                "core_pass": core_passed,
                "transfer_pass": transfer_passed,
                "retake_code": retake_answer,
                "retake_pass": retake_passed,
                "retake_core_pass": retake_core_passed,
                "retake_transfer_pass": retake_transfer_passed,
                "teaching": teaching_report,
                "evaluator": "restricted AST interpreter",
            }, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"\nCoding score: initial {initial_passed}/{len(TASKS)}; after approved corrections "
          f"{final_passed}/{len(TASKS)}. "
          f"Results saved to {results_path}.")
    print("This small exercise set is a skill check, not evidence of broad coding ability.")


def run_desktop_draft(
    checkpoint: Path,
    results_path: Path,
    allowed_title: str | None,
    task: str | None,
) -> None:
    """Draft once to an already-open, explicitly approved foreground window."""
    title = (allowed_title or input("Approved app/window title (for example, WhatsApp): ")).strip()
    request = (task or input("What should KAIN draft? ")).strip()
    if checkpoint.exists():
        brain = AutonomousBrain.from_checkpoint(str(checkpoint))
        print(f"Loaded Brain checkpoint: {checkpoint}")
    else:
        brain = AutonomousBrain()
        print("No trained checkpoint found; a fresh Brain may produce unusable text.")
    try:
        from desktop_actions import draft_to_window
        draft_to_window(brain, request, title, results_path)
    except Exception as exc:
        print(f"Desktop draft could not start: {type(exc).__name__}: {exc}")


def run_desktop_click(allowed_title: str | None, results_path: Path) -> None:
    """Offer one parent-targeted click in an approved foreground window."""
    title = (allowed_title or input("Approved app/window title: ")).strip()
    try:
        from desktop_actions import click_in_approved_window
        click_in_approved_window(title, results_path)
    except Exception as exc:
        print(f"Desktop click mode could not start: {type(exc).__name__}: {exc}")


def train_audio_corrections_if_ready(speech_checkpoint: Path) -> tuple[Any, Any] | None:
    """Offer in-session ASR training from corrected clips; return a new model only on improvement."""
    from audio_sensory import load_examples, load_model, train, validation_improved

    try:
        examples = load_examples()
    except (OSError, ValueError) as exc:
        print(f"Could not inspect saved speech lessons: {type(exc).__name__}: {exc}")
        return None
    unique_phrases = {text for _, text in examples}
    if len(examples) < 5 or len(unique_phrases) < 2:
        print(f"Saved {len(examples)} clips with {len(unique_phrases)} distinct phrases; in-session ASR training "
              "needs at least 5 clips and 2 phrases. Keep correcting transcripts as you speak.")
        return None
    if not ask_permission(f"train KAIN's speech recognizer now on {len(examples)} saved, human-corrected clips "
                          f"({len(unique_phrases)} phrases); replace its checkpoint only if held-out error improves"):
        print("Speech recognizer training skipped; saved corrections remain available for later training.")
        return None
    try:
        before, after = train(speech_checkpoint, epochs=10, batch_size=4)
        if not validation_improved(before, after):
            print(f"Speech update did not improve held-out error ({before:.1%}->{after:.1%}); "
                  "the existing speech checkpoint is unchanged.")
            return None
        learned_model = load_model(speech_checkpoint)
        print(f"Speech recognizer learned from corrections; held-out error {before:.1%}->{after:.1%}. "
              "It will handle the next turn in this voice session.")
        return learned_model
    except Exception as exc:
        print(f"Could not train the speech recognizer: {type(exc).__name__}: {exc}")
        return None


def run_voice(
    checkpoint: Path,
    results_path: Path,
    max_new_tokens: int,
    asr_model: str,
    speech_checkpoint: Path,
    teach_corrections: bool = False,
) -> None:
    """Push-to-talk using KAIN's learned audio model when available, else Whisper."""
    if block_real_device_access("live voice mode"):
        return
    try:
        import numpy as np
        import sounddevice as sd
        import pyttsx3
    except ImportError as exc:
        print(f"Voice mode dependency is missing: {exc}. Install requirements.txt and retry.")
        return

    recognizer = None
    learned_speech = None
    if speech_checkpoint.exists():
        try:
            from audio_sensory import load_model as load_audio_model
            learned_speech = load_audio_model(speech_checkpoint)
            print(f"Using KAIN's from-scratch audio checkpoint: {speech_checkpoint}")
        except Exception as exc:
            print(f"Could not load learned speech checkpoint: {type(exc).__name__}: {exc}")
            return
    else:
        if not ask_permission(f"load local pretrained Whisper '{asr_model}' fallback (download it if not cached)"):
            print("Voice check skipped.")
            return
        try:
            import whisper
        except ImportError as exc:
            print(f"Whisper fallback dependency is missing: {exc}.")
            return

    if not ask_permission("use your microphone for short push-to-talk turns; recordings stay temporary unless you separately approve saving a correction"):
        print("Voice check skipped.")
        return

    if checkpoint.exists():
        brain = AutonomousBrain.from_checkpoint(str(checkpoint))
        print(f"Loaded checkpoint: {checkpoint}")
    else:
        brain = AutonomousBrain()
        print("No trained checkpoint found; KAIN will respond from random initial weights.")

    try:
        if learned_speech is None:
            print(f"Loading Whisper '{asr_model}' on CPU. First use may download model weights.")
            recognizer = whisper.load_model(asr_model, device="cpu")
        speaker = pyttsx3.init()
    except Exception as exc:
        print(f"Could not start voice adapters: {type(exc).__name__}: {exc}")
        return

    sample_rate = 16_000
    seconds = 6
    history = ""
    print("Push-to-talk is ready. Press Enter, speak during the 6-second recording, or type /quit.")
    while True:
        command = input("\n[Enter to speak] ").strip()
        if command.lower() in {"/quit", "/exit"}:
            break
        try:
            audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
            sd.wait()
            if float(np.sqrt(np.mean(np.square(audio)))) < 0.0003:
                print("Audio was nearly silent; check the selected microphone and try again.")
                continue
            if learned_speech is not None:
                from audio_sensory import transcribe_waveform
                speech_model, speech_device = learned_speech
                question = transcribe_waveform(speech_checkpoint, audio[:, 0], speech_model, speech_device)
            else:
                transcription = recognizer.transcribe(audio[:, 0], fp16=False, verbose=False)
                question = str(transcription.get("text", "")).strip()
        except KeyboardInterrupt:
            print("\nVoice session stopped.")
            break
        except Exception as exc:
            print(f"Microphone/transcription error: {type(exc).__name__}: {exc}")
            continue

        if not question:
            print("No words recognized. Try speaking a little closer to the microphone.")
            continue
        print(f"Heard: {question}")
        raw_question = question
        if teach_corrections:
            transcript_rating = input("Did the transcript match what you said? [y/N/skip] ").strip().lower()
            if transcript_rating in {"n", "no"}:
                corrected_transcript = input("Type the exact words you spoke (blank to skip): ").strip()
                if corrected_transcript:
                    try:
                        from audio_sensory import normalize_text, save_labeled_clip
                        normalized_transcript = normalize_text(corrected_transcript)
                    except Exception as exc:
                        print(f"Could not prepare the speech correction: {type(exc).__name__}: {exc}")
                        normalized_transcript = ""
                    if normalized_transcript:
                        question = normalized_transcript
                        if ask_permission("save this microphone clip and corrected transcript locally as an audio-training example"):
                            try:
                                audio_path, _ = save_labeled_clip(audio[:, 0], normalized_transcript)
                                print(f"Saved local speech lesson: {audio_path}.")
                                updated_speech = train_audio_corrections_if_ready(speech_checkpoint)
                                if updated_speech is not None:
                                    learned_speech = updated_speech
                                    recognizer = None
                            except Exception as exc:
                                print(f"Could not save speech correction: {type(exc).__name__}: {exc}")
                        else:
                            print("Transcript correction used for this turn only; audio was not saved.")
                        append_result(results_path, f"ASR transcript correction: {raw_question}",
                                      normalized_transcript, True, "human corrected the transcript")
        prompt = f"{history}User: {question}\nKAIN:"
        answer = brain.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.7, top_k=40).strip()
        print(f"KAIN: {answer}")
        try:
            speaker.say(answer)
            speaker.runAndWait()
        except Exception as exc:
            print(f"Speech playback error: {type(exc).__name__}: {exc}")

        history = (f"{prompt} {answer}\n")[-max(500, brain.model.config.block_size * 4):]
        rating = input("Did KAIN's answer meet your goal? [y/N/skip] ").strip().lower()
        if rating in {"y", "yes", "n", "no"}:
            notes = input("Notes (optional): ").strip()
            append_result(results_path, f"spoken: {question}", answer, rating in {"y", "yes"}, notes)
            print(f"Assessment saved to {results_path}")
        if rating in {"n", "no"} and teach_corrections:
            correction = input("Parent: type the answer KAIN should have given (blank to skip): ").strip()
            if correction and ask_permission("train on this answer correction and save the Brain checkpoint"):
                try:
                    feed_report = teach_chat_correction(brain, checkpoint, question, correction)
                    print(f"Text correction trained: {feed_report.tokens:,} tokens, {feed_report.steps} updates; checkpoint saved.")
                    retake_prompt = f"{history.rsplit('User:', 1)[0]}User: {question}\nKAIN:"
                    retake = brain.generate(retake_prompt, max_new_tokens=max_new_tokens,
                                            temperature=0.2, top_k=20).strip()
                    print(f"KAIN retake: {retake}")
                    try:
                        speaker.say(retake)
                        speaker.runAndWait()
                    except Exception as exc:
                        print(f"Retake speech playback error: {type(exc).__name__}: {exc}")
                    retake_rating = input("Did the immediate retake meet your goal? [y/N] ").strip().lower()
                    if retake_rating in {"y", "yes", "n", "no"}:
                        retake_notes = input("Retake notes (optional): ").strip()
                        append_result(results_path, f"voice retake after correction: {question}", retake,
                                      retake_rating in {"y", "yes"}, retake_notes)
                        print("Immediate retake rating saved; it does not establish generalization.")
                    history = f"{history.rsplit('User:', 1)[0]}User: {question}\nKAIN: {correction}\n"
                except Exception as exc:
                    print(f"Could not train/save the answer correction: {type(exc).__name__}: {exc}")


def run_vision_assessment(
    checkpoint: Path,
    results_path: Path,
    image_path: Path | None,
    use_camera: bool,
    teach_on_correction: bool = False,
    ask_brain: bool = False,
    question: str | None = None,
    brain_checkpoint: Path = DEFAULT_CHECKPOINT,
) -> None:
    """Evaluate vision and optionally route its observation into language generation."""
    if use_camera and block_real_device_access("live camera vision"):
        return
    from vision_sensory import (COLORS, SHAPES, choose_device, load_labeled_images,
                                load_model, predict_image, save_labeled_image,
                                teach_labeled_image)

    device = choose_device()
    try:
        model = load_model(checkpoint, device)
    except (OSError, ValueError) as exc:
        print(f"Vision learner unavailable: {exc}")
        print(f"Train the Phase 0 visual branch first: python vision_sensory.py train --checkpoint {checkpoint}")
        return

    def report(image, source: str) -> tuple[str, str, bool]:
        prediction = predict_image(model, image, device)
        text = prediction.to_text()
        print(f"{source}: {text}")
        return source, text, prediction.in_scope

    last_result: tuple[str, str, bool] | None = None
    last_image = None
    if image_path is not None:
        from PIL import Image
        try:
            with Image.open(image_path) as image:
                last_image = image.copy()
                last_result = report(last_image, f"Image {image_path}")
        except (OSError, ValueError) as exc:
            print(f"Could not read image {image_path}: {exc}")
            return
    elif use_camera:
        import cv2
        from PIL import Image
        if not ask_permission("open the default camera for live shape/color classification; frames will not be saved"):
            print("Camera vision test skipped.")
            return
        camera = cv2.VideoCapture(0)
        try:
            if not camera.isOpened():
                print("Could not open camera 0. Check OS camera permissions and connection.")
                return
            print("Press C to classify the current frame; press Q or Esc to exit.")
            prediction_text = "Move one clear colored shape into view"
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Camera stopped returning frames.")
                    break
                key = cv2.waitKey(1) & 0xFF
                if key == ord("c"):
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    last_image = Image.fromarray(rgb)
                    last_result = report(last_image, "Camera frame")
                    prediction_text = last_result[1]
                cv2.putText(frame, prediction_text[:90], (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (20, 230, 40), 2, cv2.LINE_AA)
                cv2.imshow("KAIN Phase 0 vision test (C=classify, Q=quit)", frame)
                if key in (ord("q"), 27):
                    break
                if key == ord("c") and last_result:
                    print("Current classification:", last_result[1])
        finally:
            camera.release()
            cv2.destroyAllWindows()

    if last_result and last_result[2]:
        passed = input("Did the shape and color labels match the picture? [y/N] ").strip().lower() in {"y", "yes"}
        if not passed and teach_on_correction and last_image is not None:
            print("Teach from this image using one label from each list:")
            print("Shapes:", ", ".join(SHAPES))
            print("Colors:", ", ".join(COLORS))
            true_shape = input("Correct shape: ").strip().lower()
            true_color = input("Correct color: ").strip().lower()
            if true_shape not in SHAPES or true_color not in COLORS:
                print("Correction ignored: labels must match the listed Phase 0 classes.")
            else:
                try:
                    replay_examples = load_labeled_images()
                    saved_lesson = False
                    if ask_permission("save this image and its corrected shape/color labels locally for future vision training"):
                        lesson_path = save_labeled_image(last_image, true_shape, true_color)
                        saved_lesson = True
                        print(f"Saved labeled vision lesson: {lesson_path}")
                    accepted, before, after, real_validation = teach_labeled_image(
                        model, last_image, true_shape, true_color, device, checkpoint,
                        replay_examples=replay_examples,
                    )
                    outcome = "learned and saved" if accepted else "rejected to protect existing skill"
                    print(f"Correction {outcome}. Synthetic replay accuracy: "
                          f"shape {before[0]:.1%}->{after[0]:.1%}, color {before[1]:.1%}->{after[1]:.1%}.")
                    if real_validation is not None:
                        print(f"Held-out human-labeled image accuracy: shape {real_validation[0]:.1%}, "
                              f"color {real_validation[1]:.1%}; checkpoint saved only if it did not regress.")
                    else:
                        print("Real-image forgetting guard activates after at least five distinct archived "
                              "human-labeled images; this correction uses synthetic replay checks for now.")
                    if saved_lesson:
                        print(f"The saved image and label are available for future correction replay; "
                              f"{len(replay_examples)} stored lessons were included.")
                    else:
                        print("This correction was used in this training run only; no new image was retained.")
                    if accepted:
                        last_result = report(last_image, last_result[0])
                except Exception as exc:
                    print(f"Could not apply correction: {type(exc).__name__}: {exc}")
        notes = input("Notes (optional): ").strip()
        append_result(results_path, f"vision: {last_result[0]}", last_result[1], passed, notes)
        print(f"Assessment saved to {results_path}")

        if ask_brain:
            user_question = (question or input("Ask KAIN about what it saw: ")).strip()
            if not user_question:
                print("Visual question skipped because it was empty.")
                return
            if brain_checkpoint.exists():
                brain = AutonomousBrain.from_checkpoint(str(brain_checkpoint))
            else:
                brain = AutonomousBrain()
                print("No trained text checkpoint found; response will use fresh weights.")
            observation = last_result[1].split(" (shape confidence", 1)[0]
            prompt = ("A separate visual sensor reports: " + observation + "\n"
                      f"User question: {user_question}\nKAIN:")
            answer = brain.generate(prompt, max_new_tokens=120, temperature=0.2, top_k=20).strip()
            print(f"KAIN: {answer}")
            rating = input("Did KAIN answer appropriately based on the visual observation? [y/N/skip] ").strip().lower()
            if rating in {"y", "yes", "n", "no"}:
                evaluator_notes = input("Notes (optional): ").strip()
                append_result(results_path, f"visual question: {user_question}", answer,
                              rating in {"y", "yes"}, evaluator_notes)
                print(f"Assessment saved to {results_path}")
    elif last_result:
        print("Image assessment and Brain handoff skipped: this image is outside the vision learner's supported input scope.")


def _main_unlocked() -> int:
    parser = argparse.ArgumentParser(description="Run human-supervised KAIN assessment checks.")
    parser.add_argument("--mode", choices=("chat", "voice", "vision", "mastery", "skill", "rollback", "coding", "devices", "desktop", "desktop-click", "all"), default="chat")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results", type=Path, default=ROOT / "assessment_results.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--asr-model", choices=("tiny", "base", "small"), default="tiny",
                        help="local Whisper model for voice mode; first use downloads weights")
    parser.add_argument("--speech-checkpoint", type=Path, default=ROOT / "phase0_audio.pt",
                        help="from-scratch speech checkpoint; preferred in voice mode when present")
    parser.add_argument("--vision-checkpoint", type=Path, default=ROOT / "phase0_vision.pt")
    parser.add_argument("--image", type=Path, help="test a still image with the Phase 0 vision learner")
    parser.add_argument("--camera", action="store_true", help="test frames from the default camera")
    parser.add_argument("--teach-on-correction", action="store_true",
                        help="learn a corrected Phase 0 label from the current image and save if replay validation holds")
    parser.add_argument("--ask-brain", action="store_true",
                        help="send the visual branch's label to the text Brain for a question-answer turn")
    parser.add_argument("--question", help="question to ask about the image observation (requires --ask-brain)")
    parser.add_argument("--subject", choices=("language and perception",),
                        help="subject to assess in mastery mode")
    parser.add_argument("--mastery-ledger", type=Path, default=DEFAULT_MASTERY_LEDGER)
    parser.add_argument("--skill", help="any skill/topic name to assess in skill mode")
    parser.add_argument("--skill-ledger", type=Path, default=ROOT / "skill_assessments.jsonl")
    parser.add_argument("--coding-results", type=Path, default=ROOT / "coding_assessments.jsonl")
    parser.add_argument("--teach-corrections", action="store_true",
                        help="offer human corrections in chat/coding modes, with consent, training, and retest")
    parser.add_argument("--window-title", help="required foreground window title scope for desktop mode")
    parser.add_argument("--desktop-task", help="message intent for KAIN to draft")
    parser.add_argument("--desktop-results", type=Path, default=ROOT / "desktop_assessments.jsonl")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")

    if args.mode in {"devices", "all"}:
        run_camera_check()
        run_audio_checks()
    if args.mode in {"desktop", "all"}:
        run_desktop_draft(args.checkpoint, args.desktop_results, args.window_title, args.desktop_task)
    if args.mode == "desktop-click":
        run_desktop_click(args.window_title, args.desktop_results)
    if args.mode in {"chat", "all"}:
        run_chat(args.checkpoint, args.results, args.max_new_tokens, args.teach_corrections)
    if args.mode in {"voice", "all"}:
        run_voice(args.checkpoint, args.results, args.max_new_tokens, args.asr_model,
                  args.speech_checkpoint, args.teach_corrections)
    if args.mode == "vision":
        if bool(args.image) == bool(args.camera):
            parser.error("vision mode requires exactly one of --image or --camera")
        if args.question and not args.ask_brain:
            parser.error("--question requires --ask-brain")
        run_vision_assessment(args.vision_checkpoint, args.results, args.image, args.camera,
                              args.teach_on_correction, args.ask_brain, args.question, args.checkpoint)
    if args.mode == "mastery":
        if not args.subject:
            parser.error("mastery mode requires --subject")
        run_mastery_assessment(args.checkpoint, args.mastery_ledger, args.subject, args.max_new_tokens)
    if args.mode == "skill":
        if not args.skill:
            parser.error("skill mode requires --skill")
        run_skill_assessment(args.checkpoint, args.skill_ledger, args.skill, args.max_new_tokens)
    if args.mode == "rollback":
        run_rollback(args.checkpoint)
    if args.mode == "coding":
        run_coding_assessment(args.checkpoint, args.coding_results, args.max_new_tokens,
                              args.teach_corrections)
    return 0


def main() -> int:
    # Parse the checkpoint and write modes early so assessment/correction sessions
    # share the same cross-process lock as the tutors and CLI trainer.
    guard = argparse.ArgumentParser(add_help=False)
    guard.add_argument("--mode", choices=("chat", "voice", "vision", "mastery", "skill", "rollback",
                                          "coding", "devices", "desktop", "desktop-click", "all"),
                       default="chat")
    guard.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    guard.add_argument("--teach-corrections", action="store_true")
    selected, _ = guard.parse_known_args()
    checkpoint = _configured_path(selected.checkpoint)
    writes_brain = selected.mode == "rollback" or (
        selected.teach_corrections and selected.mode in {"chat", "voice", "coding", "all"}
    )
    lock_required = writes_brain or selected.mode == "mastery"
    lock = CheckpointLock(checkpoint) if lock_required else nullcontext()
    try:
        with lock:
            return _main_unlocked()
    except CheckpointBusyError as exc:
        print(f"Assessment did not start: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
