"""Checks for Phase 7 (quiz-and-keep learning) and Phase 8 (safe self-improvement).

    .\\venv\\Scripts\\python.exe test_phases_7_8.py

The quiz gate is exercised with a scripted stand-in brain so the keep/reject
decision is deterministic; the sandbox/approve/rollback checks run real pytest
in a real throwaway folder.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")


# --------------------------------------------------------------------------- #
# Phase 7 — quiz gate
# --------------------------------------------------------------------------- #
class FakeBrain:
    """Minimal stand-in for AutonomousBrain: answers from a fixed script."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.saved: list[str] = []
        self.loaded: str | None = None
        self.trained = 0

    @property
    def global_step(self) -> int:
        return self.trained

    def generate(self, prompt: str, max_new_tokens: int = 40, temperature: float = 0.0) -> str:
        return self.answers.pop(0) if self.answers else ""

    def feed_text(self, text: str, epochs: int = 1, domain: str = "default", **_: object):
        self.trained += 1
        return SimpleNamespace(last_loss=0.42)

    def save_checkpoint(self, path: str) -> None:
        self.saved.append(str(path))
        Path(path).write_text("saved", encoding="utf-8")

    def load_checkpoint(self, path: str) -> None:
        self.loaded = str(path)


def build_learner(brain: FakeBrain, checkpoint: Path):
    import world_learner as wl

    def no_network(_query: str):
        raise RuntimeError("offline in tests")

    wl.fetch_live_browser_page = no_network
    wl.LEDGER_FILE = checkpoint.parent / "_test_ledger.jsonl"
    learner = object.__new__(wl.WorldLearnerAgent)
    learner.checkpoint_path = str(checkpoint)
    learner.brain = brain
    return learner, wl


def test_quiz_gate(tmp: Path) -> None:
    topic = {
        "topic": "Photosynthesis",
        "domain": "Biology",
        "query": "Photosynthesis",
        "summary": "Photosynthesis is the biological process by which plants use sunlight to make oxygen and sugar.",
    }

    # Keep path: the answer gets better after learning.
    ckpt = tmp / "keep.pt"
    ckpt.write_text("weights", encoding="utf-8")
    brain = FakeBrain(["I do not know.", "Plants use sunlight to make oxygen and sugar."])
    learner, wl = build_learner(brain, ckpt)
    kept = learner.learn_topic_gated(topic, epochs=2)
    check("phase7: keeps a lesson that improves the quiz", kept["kept"] is True, f"{kept['score_before']} -> {kept['score_after']}")
    check("phase7: kept lesson is saved", len(brain.saved) == 1 and brain.loaded is None)
    check("phase7: keep writes a ledger entry", wl.LEDGER_FILE.exists() and len(wl.LEDGER_FILE.read_text(encoding="utf-8").splitlines()) == 1)

    # Reject path: the answer stays wrong, so the weights are rolled back.
    ckpt2 = tmp / "reject.pt"
    ckpt2.write_text("original-weights", encoding="utf-8")
    brain2 = FakeBrain(["I do not know.", "Bananas are yellow."])
    learner2, _ = build_learner(brain2, ckpt2)
    rejected = learner2.learn_topic_gated(topic, epochs=2)
    check("phase7: rejects a lesson that does not improve the quiz", rejected["kept"] is False, f"score {rejected['score_after']}")
    check("phase7: rejected lesson reloads the saved checkpoint", brain2.loaded is not None and brain2.saved == [])
    check("phase7: rollback file is cleaned up", not (tmp / "_lesson_rollback.pt").exists())


# --------------------------------------------------------------------------- #
# Phase 8 — propose -> sandbox test -> approve -> rollback
# --------------------------------------------------------------------------- #
GOOD_CODE = "def double(n):\n    return n * 2\n"
GOOD_TEST = "from kain_test_skill import double\n\ndef test_double():\n    assert double(4) == 8\n"
BAD_CODE = "def double(n):\n    return n + 1\n"
BAD_TEST = "from kain_test_skill import double\n\ndef test_double():\n    assert double(4) == 8\n"


def test_self_improvement() -> None:
    from self_improvement import SKILLS_DIR, SelfImprovement

    improvement = SelfImprovement()
    installed = SKILLS_DIR / "kain_test_skill.py"
    installed.unlink(missing_ok=True)

    refused = improvement.propose("kain_test_skill", BAD_CODE, BAD_TEST)
    check("phase8: a skill that fails its test is refused", refused["ok"] is False and refused["status"] == "refused")
    check("phase8: refused skill is not installed", not installed.exists())

    tested = improvement.propose("kain_test_skill", GOOD_CODE, GOOD_TEST)
    check("phase8: a passing skill is tested but not installed", tested["ok"] is True and tested["needs_approval"] is True)
    check("phase8: nothing is installed before approval", not installed.exists())

    approved = improvement.approve(tested["proposal_id"])
    check("phase8: approval installs the skill", approved["ok"] is True and installed.exists() and "return n * 2" in installed.read_text(encoding="utf-8"))

    # A second version, then rollback should bring the first one back.
    improved = improvement.propose("kain_test_skill", GOOD_CODE.replace("2", "3"), GOOD_TEST.replace("== 8", "== 12"))
    second = improvement.approve(improved["proposal_id"])
    check("phase8: second approval backs up the existing skill", bool(second.get("backup")) and "3" in installed.read_text(encoding="utf-8"))

    rolled = improvement.rollback("kain_test_skill")
    check("phase8: rollback restores the previous version", rolled["ok"] is True and "return n * 2" in installed.read_text(encoding="utf-8"))
    check("phase8: rollback is recorded in history", any(p["status"] == "rolled_back" for p in improvement.history()))

    final = improvement.rollback("kain_test_skill")
    check("phase8: rollback with no earlier version removes the skill", final["ok"] is True and not installed.exists())
    installed.unlink(missing_ok=True)
    (SKILLS_DIR / "test_kain_test_skill.py").unlink(missing_ok=True)


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        test_quiz_gate(Path(tmp))
    test_self_improvement()

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\nPHASES 7/8: {passed}/{len(RESULTS)} checks passed")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
