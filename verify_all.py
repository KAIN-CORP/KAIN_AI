"""Run the KAIN_AI evidence gates and save a machine-readable result.

This verifier reports only checks that it actually performed. Missing or
unmeasured evidence is a failure; it is never guessed or filled with a mock.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "VERIFY_RESULT.json"
LOG_PATH = ROOT / "VERIFICATION_LOG.md"
BASELINE_TEST_MARKER = "Baseline root test count:"
GATE_IDS = [f"G{i:02d}" for i in range(1, 23)]
TEST_OUTPUT: dict[str, str] = {"text": ""}


def parse_pytest_summary(output: str) -> dict[str, int] | None:
    """Parse pytest's final real summary line; return None when absent."""
    match = re.search(
        r"(?P<passed>\d+) passed(?:,\s*(?P<subtests>\d+) subtests passed)?"
        r"(?:,\s*(?P<skipped>\d+) skipped)?"
        r"(?:,\s*(?P<failed>\d+) failed)?"
        r"(?:,\s*(?P<errors>\d+) errors?)?\s+in\s+[^\r\n]+",
        output,
    )
    if not match:
        return None
    return {key: int(value or 0) for key, value in match.groupdict().items()}


def run_command(command: list[str], cwd: Path = ROOT, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    """Run a check without a shell and capture its real output."""
    return subprocess.run(
        command,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _baseline_test_count() -> int | None:
    try:
        log_text = LOG_PATH.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(re.escape(BASELINE_TEST_MARKER) + r"\s*(\d+)", log_text)
    return int(match.group(1)) if match else None


def fresh_clone_gate_results_valid(result: dict[str, Any]) -> bool:
    """Accept a clean clone with all gates passing, or only G16 honestly unmet.

    The captured clone snapshot can show G21 failing because a verifier writes
    its result after evaluating G21. That one self-reference is ignored here.
    """
    gates = result.get("gates")
    if not isinstance(gates, list):
        return False
    statuses = {gate.get("id"): gate.get("status") for gate in gates if isinstance(gate, dict)}
    if set(statuses) != set(GATE_IDS) or len(gates) != len(GATE_IDS):
        return False
    failed = sum(status != "PASS" for status in statuses.values())
    if result.get("failed") != failed:
        return False
    if failed == 0:
        return all(status == "PASS" for status in statuses.values())
    return (statuses.get("G16") == "FAIL"
            and all(status == "PASS" for gate_id, status in statuses.items()
                    if gate_id not in {"G16", "G21"})
            and statuses.get("G21") in {"PASS", "FAIL"}
            and failed <= 2)


def _text_files() -> list[Path]:
    ignored = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".fresh_clone_audit"}
    paths: list[Path] = []
    for current, dirs, names in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name not in ignored]
        for name in names:
            path = Path(current) / name
            if path == RESULT_PATH or path == LOG_PATH or path.suffix.lower() in {
                ".pyc", ".pt", ".pth", ".bin", ".png", ".jpg", ".jpeg", ".wav", ".mp4",
            }:
                continue
            paths.append(path)
    return paths


def _gate_file(path: Path, label: str | None = None) -> tuple[bool, str]:
    if path.is_file() and path.stat().st_size > 0:
        return True, f"{label or path.relative_to(ROOT)} exists ({path.stat().st_size} bytes)"
    return False, f"{label or path.relative_to(ROOT)} is missing or empty"


def _gate_tests() -> tuple[bool, str, str]:
    root = run_command([sys.executable, "-m", "pytest", "-q", "--ignore=jarvis", "--ignore=.fresh_clone_audit"])
    nested = run_command([sys.executable, "-m", "pytest", "-q"], cwd=ROOT / "jarvis")
    combined = "\n--- nested scaffold tests ---\n".join(
        [root.stdout + root.stderr, nested.stdout + nested.stderr]
    )
    root_summary = parse_pytest_summary(root.stdout + root.stderr)
    nested_summary = parse_pytest_summary(nested.stdout + nested.stderr)
    baseline = _baseline_test_count()
    valid = (
        root.returncode == 0
        and nested.returncode == 0
        and root_summary is not None
        and nested_summary is not None
        and baseline is not None
        and root_summary["passed"] >= baseline
        and root_summary["skipped"] == 0
        and nested_summary["skipped"] == 0
        and root_summary["failed"] == 0
        and nested_summary["failed"] == 0
        and root_summary["errors"] == 0
        and nested_summary["errors"] == 0
    )
    reason = (
        f"root={root_summary}, nested={nested_summary}, baseline={baseline}; "
        f"exit codes root={root.returncode}, nested={nested.returncode}"
    )
    return valid, reason, combined


def _gate_notebooks() -> tuple[bool, str]:
    notebook_paths = [ROOT / "cloud" / "colab_train.ipynb", ROOT / "cloud" / "kaggle_train.ipynb"]
    for path in notebook_paths:
        if not path.is_file():
            return False, f"{path.relative_to(ROOT)} is missing from the canonical project root"
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"{path.name} does not parse ({type(exc).__name__})"
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook.get("cells", []))
        placeholders = re.findall(r"(?:PASTE_[A-Z0-9_]+|YOUR_REPO|YOUR-REPO|TODO)", source, re.I)
        if any(value.upper() != "PASTE_YOUR_KAIN_AI_GIT_URL_HERE" for value in placeholders):
            return False, f"{path.name} has an unresolved placeholder outside REPO_URL"
    return True, "both canonical cloud notebooks parse and have only the documented REPO_URL placeholder"


def _gate_no_secrets() -> tuple[bool, str]:
    tracked = run_command(["git", "ls-files", "-z"])
    if tracked.returncode != 0:
        return False, "could not inspect the Git file list"
    token_pattern = re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")
    assignment_pattern = re.compile(
        r"(?im)^\s*(?:OPENAI_API_KEY|TEACHER_API_KEY|ENGINEER_API_KEY)\s*=\s*([^\s#]+)"
    )
    examples = {".env.example", "jarvis/.env.example"}
    for name in tracked.stdout.split("\0"):
        if not name or name in examples or Path(name).name.endswith(".example"):
            continue
        path = ROOT / name
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        has_token = token_pattern.search(content) is not None
        assignments = assignment_pattern.findall(content)
        has_value = any(value.strip().strip("\"'") for value in assignments)
        if has_token or has_value:
            return False, f"possible credential value found in tracked file {name}; value suppressed"
    for name in (".env", "jarvis/.env"):
        if run_command(["git", "ls-files", "--error-unmatch", name]).returncode == 0:
            return False, f"private environment file {name} is tracked"
    return True, "no credential values found in tracked text; environment files are not tracked"


def _run_gates() -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []

    def add(gate_id: str, check: Callable[[], tuple[bool, str]]) -> None:
        started = time.monotonic()
        try:
            passed, reason = check()
            status = "PASS" if passed else "FAIL"
        except Exception as exc:  # every gate reports its failure instead of hiding it
            status, reason = "FAIL", f"check raised {type(exc).__name__}"
        gates.append({"id": gate_id, "status": status, "reason": reason,
                      "seconds": round(time.monotonic() - started, 3)})

    def python_install() -> tuple[bool, str]:
        version = sys.version_info
        pip = run_command([sys.executable, "-m", "pip", "check"])
        in_project_env = Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8") if (ROOT / "requirements.txt").exists() else ""
        has_unpinned = any(line.strip() and not line.lstrip().startswith("#") and "==" not in line
                           for line in requirements.splitlines())
        audit_path = ROOT / "FRESH_CLONE_AUDIT.md"
        audit_text = audit_path.read_text(encoding="utf-8").lower() if audit_path.exists() else ""
        fresh_install_recorded = "requirements install exit code: 0" in audit_text
        passed = (version >= (3, 10) and in_project_env and pip.returncode == 0
                  and not has_unpinned and fresh_install_recorded)
        return passed, (f"Python {version.major}.{version.minor}.{version.micro}; in root .venv={in_project_env}; "
                        f"pip check exit={pip.returncode}; unpinned requirements={has_unpinned}; "
                        f"fresh-clone requirements install recorded={fresh_install_recorded}")

    add("G01", python_install)

    def torch_check() -> tuple[bool, str]:
        import torch
        tensor = torch.rand((2, 2), device="cpu")
        return tensor.shape == (2, 2) and bool(torch.isfinite(tensor).all()), f"PyTorch {torch.__version__}; CPU tensor operation succeeded"
    add("G02", torch_check)

    def test_suite_check() -> tuple[bool, str]:
        passed, reason, output = _gate_tests()
        TEST_OUTPUT["text"] = output
        return passed, reason
    add("G03", test_suite_check)

    def overfit_check() -> tuple[bool, str]:
        path = ROOT / "training" / "overfit_proof.py"
        if not path.exists():
            return False, "no real training/overfit_proof.py records initial and final CPU loss"
        result = run_command([sys.executable, "-m", "training.overfit_proof"])
        return result.returncode == 0, (result.stdout + result.stderr).strip()[-1000:] or f"exit {result.returncode}"
    add("G04", overfit_check)

    def resume_check() -> tuple[bool, str]:
        result = run_command([sys.executable, "-m", "pytest", "-q",
                              "test_resume_equivalence.py", "test_file_cursor_resume.py"])
        return result.returncode == 0, (result.stdout + result.stderr).strip()[-1000:] or "model/data resume tests missing"
    add("G05", resume_check)

    def data_check() -> tuple[bool, str]:
        result = run_command([sys.executable, "-m", "pytest", "-q", "test_data_pipeline.py"])
        return result.returncode == 0, (result.stdout + result.stderr).strip()[-1000:] or "streaming and leakage test missing"
    add("G06", data_check)

    def tokenizer_check() -> tuple[bool, str]:
        result = run_command([sys.executable, "-m", "pytest", "-q", "test_tokenizer_scale.py"])
        return result.returncode == 0, (result.stdout + result.stderr).strip()[-1000:] or "50 MB tokenizer speed test missing"
    add("G07", tokenizer_check)

    def parameter_check() -> tuple[bool, str]:
        result = run_command([sys.executable, "-m", "pytest", "-q", "test_parameter_count.py"])
        return result.returncode == 0, (result.stdout + result.stderr).strip()[-1000:] or "parameter-count/config-size test missing"
    add("G08", parameter_check)

    def code_execution_check() -> tuple[bool, str]:
        result = run_command([sys.executable, "-m", "pytest", "-q", "test_code_execution_limits.py"])
        return result.returncode == 0, (result.stdout + result.stderr).strip()[-1000:] or "memory-bomb and timeout tests missing"
    add("G09", code_execution_check)

    def safety_check() -> tuple[bool, str]:
        result = run_command([sys.executable, "-m", "pytest", "-q", "test_hardware_safety.py"])
        label_paths = [ROOT / "README.md", ROOT / "safety" / "hardware_estop.py",
                       ROOT / "safety" / "limits.yaml", ROOT / "safety" / "mock_boundary.py"]
        labels = all(path.exists() and "MOCK" in path.read_text(encoding="utf-8", errors="ignore")
                     for path in label_paths)
        boundary_test = run_command([sys.executable, "-m", "pytest", "-q", "test_mock_boundary.py"])
        passed = result.returncode == 0 and boundary_test.returncode == 0 and labels
        reason = (result.stdout + result.stderr + "\n" + boundary_test.stdout + boundary_test.stderr).strip()[-1000:]
        return passed, reason or f"MOCK labels present={labels}; hardware safety tests required"
    add("G10", safety_check)

    def training_log_check() -> tuple[bool, str]:
        path = ROOT / "reports" / "train_log.csv"
        if not path.is_file():
            return False, "no real reports/train_log.csv exists"
        with path.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) < 2:
            return False, "training log needs a header and multiple measured rows"
        latest_run = rows[-1]["run_id"]
        run_rows = [row for row in rows if row["run_id"] == latest_run]
        if len(run_rows) < 2:
            return False, "latest run needs before and after measurements"
        train_start, train_end = float(run_rows[0]["train_loss"]), float(run_rows[-1]["train_loss"])
        val_start, val_end = float(run_rows[0]["val_loss"]), float(run_rows[-1]["val_loss"])
        passed = train_end < train_start and val_end < val_start
        return passed, (f"latest run {latest_run}: train loss {train_start:.6f}->{train_end:.6f}; "
                        f"validation loss {val_start:.6f}->{val_end:.6f}")
    add("G11", training_log_check)

    def artifacts_check() -> tuple[bool, str]:
        expected = [ROOT / "loss.png", ROOT / "samples.md",
                    ROOT / "checkpoints" / "memmap_demo_train.pt",
                    ROOT / "data" / "token_memmap" / "train.bin",
                    ROOT / "data" / "token_memmap" / "val.bin",
                    ROOT / "data" / "token_memmap" / "metadata.json"]
        missing = [str(path.relative_to(ROOT)) for path in expected if not path.is_file() or path.stat().st_size == 0]
        return not missing, f"missing or empty real training artifacts: {missing}" if missing else "loss plot, samples, and checkpoint are non-empty"
    add("G12", artifacts_check)

    def tutor_check() -> tuple[bool, str]:
        tests = ROOT / "test_tutor_loop.py"
        required = [ROOT / "tutor_log.csv", ROOT / "mastery_progress.png"]
        if not tests.is_file() or any(not p.is_file() or p.stat().st_size == 0 for p in required):
            return False, "automated tutor loop tests and log-derived progress chart are not complete"
        result = run_command([sys.executable, "-m", "pytest", "-q", str(tests)])
        return result.returncode == 0, (result.stdout + result.stderr).strip()[-1000:]
    add("G13", tutor_check)

    def resumable_tutor_check() -> tuple[bool, str]:
        path = ROOT / "test_tutor_loop.py"
        if not path.is_file() or "resume" not in path.read_text(encoding="utf-8").lower():
            return False, "no tutor interruption/resume test exists"
        result = run_command([sys.executable, "-m", "pytest", "-q", str(path), "-k", "resume"])
        return result.returncode == 0, (result.stdout + result.stderr).strip()[-1000:]
    add("G14", resumable_tutor_check)

    def exam_check() -> tuple[bool, str]:
        path = ROOT / "EVAL_REPORT.md"
        if not path.is_file():
            return False, "EVAL_REPORT.md with per-topic and overall exam results is missing"
        text = path.read_text(encoding="utf-8")
        count = re.search(r"(?im)^exam questions:\s*(\d+)", text)
        if not count or int(count.group(1)) < 100 or "overlap check: pass" not in text.lower():
            return False, "exam must document 100+ questions and a passing data/quiz overlap check"
        return True, "100+ held-out questions and documented overlap check"
    add("G15", exam_check)

    def mastery_check() -> tuple[bool, str]:
        path = ROOT / "tutor_report.md"
        if not path.is_file():
            path = ROOT / "reports" / "tutor_report.md"
        if not path.is_file():
            return False, "tutor_report.md with measured mastery status is missing"
        text = path.read_text(encoding="utf-8").lower()
        if "status: not_met" in text or "not_mastered" in text:
            return False, "real tutor report records at least one topic below its unchanged threshold"
        return ("status: mastered" in text, "tutor report must explicitly record measured mastery for every topic")
    add("G16", mastery_check)

    def sources_check() -> tuple[bool, str]:
        path = ROOT / "DATA_SOURCES.md"
        if not path.is_file():
            return False, "DATA_SOURCES.md is missing"
        text = path.read_text(encoding="utf-8").lower()
        return "source" in text and "license" in text and "provenance" in text, "dataset source, license, and provenance fields are required"
    add("G17", sources_check)

    add("G18", _gate_notebooks)
    add("G19", _gate_no_secrets)

    def guide_check() -> tuple[bool, str]:
        path = ROOT / "TRAIN_GUIDE.md"
        if not path.is_file():
            return False, "TRAIN_GUIDE.md is missing"
        text = path.read_text(encoding="utf-8")
        headings = [line for line in text.splitlines() if re.match(r"^#{1,3}\s+\d+[.) ]", line)]
        return len(headings) >= 10, f"found {len(headings)} numbered guide sections; 10 are required"
    add("G20", guide_check)

    def fresh_clone_check() -> tuple[bool, str]:
        # The fresh clone may only have G16 NOT_MET, which correctly makes
        # verify_all.py exit 1. Validate its captured machine-readable results.
        path = ROOT / "FRESH_CLONE_AUDIT.json"
        if not path.is_file():
            return False, "FRESH_CLONE_AUDIT.json is missing; independent clone/venv run has not been recorded"
        try:
            audit = json.loads(path.read_text(encoding="utf-8"))
            clone_result = audit["verifier_result"]
            statuses = {gate["id"]: gate["status"] for gate in clone_result["gates"]}
            setup_ok = (audit["requirements_install_exit"] == 0
                        and audit["guide_short_test_exit"] == 0
                        and audit["full_test_exit"] == 0)
            child_gates_valid = fresh_clone_gate_results_valid(clone_result)
            passed = setup_ok and child_gates_valid
            return passed, (f"fresh-clone setup exits install/guide/tests="
                            f"{audit['requirements_install_exit']}/{audit['guide_short_test_exit']}/{audit['full_test_exit']}; "
                            f"fresh verifier passes={clone_result['passed']}, fails={clone_result['failed']}, "
                            f"child gate results valid={child_gates_valid}")
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return False, f"fresh-clone evidence is incomplete ({type(exc).__name__})"
    add("G21", fresh_clone_check)

    def records_check() -> tuple[bool, str]:
        expected = ["HUMAN_TODO.md", "DECISIONS.md", "VERIFICATION_LOG.md", "STATE.md", "FINAL_REPORT.md"]
        missing = [name for name in expected if not (ROOT / name).is_file()]
        return not missing, f"missing records: {missing}" if missing else "all required records exist"
    add("G22", records_check)

    return gates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-only", action="store_true", help="also save JSON but suppress one-line gate output")
    args = parser.parse_args(argv)
    started = time.monotonic()
    gates = _run_gates()
    for gate in gates:
        if not args.json_only:
            print(f"{gate['id']} {gate['status']}: {gate['reason'].replace(chr(10), ' ')[:350]}")
    result = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "project_root": str(ROOT),
        "gates": gates,
        "passed": sum(gate["status"] == "PASS" for gate in gates),
        "failed": sum(gate["status"] != "PASS" for gate in gates),
        "duration_seconds": round(time.monotonic() - started, 3),
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"\n## Verifier run {result['timestamp_utc']}\n\n")
        stream.write(f"Command: `{Path(sys.executable).name} verify_all.py`\n\n")
        for gate in gates:
            stream.write(f"- {gate['id']} {gate['status']}: {gate['reason']}\n")
        if TEST_OUTPUT["text"]:
            stream.write("\n### Captured test command output\n\n```text\n")
            stream.write(TEST_OUTPUT["text"].rstrip() + "\n```\n")
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
