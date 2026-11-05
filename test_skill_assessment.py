"""Checks for open-ended, human-rated skill assessments."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from live_assessment import run_skill_assessment


class SkillAssessmentTests(unittest.TestCase):
    def test_any_named_skill_is_assessed_and_saved_without_phase_promotion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-skill-assessment-") as tmp:
            root = Path(tmp)
            checkpoint = root / "missing.pt"
            ledger = root / "skill-assessments.jsonl"
            prompts = []

            class Brain:
                def generate(self, prompt, **kwargs):
                    prompts.append(prompt)
                    return "A sample answer."

            answers = iter([
                "task 1", "yes", "task 2", "yes", "task 3", "yes",
                "task 4", "no", "task 5", "no",
            ])
            with patch("live_assessment.AutonomousBrain", return_value=Brain()), \
                    patch("builtins.input", side_effect=lambda _prompt: next(answers)):
                run_skill_assessment(checkpoint, ledger, "  cooking   rice ", 40)

            record = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["skill"], "cooking rice")
            self.assertEqual(record["score"], 0.6)
            self.assertFalse(record["passed"])
            self.assertEqual(len(record["items"]), 5)
            self.assertTrue(all("Skill being assessed: cooking rice" in prompt for prompt in prompts))
            self.assertIn("no automatic phase promotion", record["assessment_scope"])
            self.assertIsNone(record["checkpoint_sha256"])

    def test_cancelled_assessment_does_not_write_a_record(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-skill-assessment-") as tmp:
            root = Path(tmp)
            checkpoint = root / "missing.pt"
            ledger = root / "skill-assessments.jsonl"

            class Brain:
                def generate(self, _prompt, **_kwargs):
                    return "answer"

            with patch("live_assessment.AutonomousBrain", return_value=Brain()), \
                    patch("builtins.input", return_value="/quit"):
                run_skill_assessment(checkpoint, ledger, "woodworking", 40)
            self.assertFalse(ledger.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
