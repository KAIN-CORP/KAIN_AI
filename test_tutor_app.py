"""Small regression checks for the browser tutor's evidence gates."""

from __future__ import annotations

import tempfile
import threading
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tutor_app import BrainManager, CURRICULUM, TRANSFER_EXAMS, fetch_web_facts


class TutorAppProgressTests(unittest.TestCase):
    def _manager(self) -> BrainManager:
        manager = BrainManager.__new__(BrainManager)
        manager.current_stage = 0
        manager.current_lesson_index = 0
        manager.verified_lessons = set()
        manager.mastery_count = 0
        manager.assessment_history = deque(maxlen=200)
        manager.model_lock = threading.RLock()
        return manager

    def test_later_stage_stays_locked_until_previous_lessons_are_verified(self) -> None:
        manager = self._manager()
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "browser-state.json"
            with patch("tutor_app.BROWSER_STATE_PATH", state_path):
                with self.assertRaises(PermissionError):
                    manager.set_stage(1)
                manager.verified_lessons = {
                    manager._lesson_key(0, index)
                    for index in range(len(CURRICULUM[0]["lessons"]))
                }
                manager.set_stage(1)
                self.assertEqual(manager.current_stage, 1)
                self.assertTrue(state_path.exists())

    def test_unlock_requires_all_earlier_stages_not_only_the_previous_one(self) -> None:
        manager = self._manager()
        manager.verified_lessons = {
            manager._lesson_key(0, index)
            for index in range(len(CURRICULUM[0]["lessons"]))
        }
        manager.verified_lessons.update({
            manager._lesson_key(2, index)
            for index in range(len(CURRICULUM[2]["lessons"]))
        })
        self.assertFalse(manager._stage_is_unlocked(3))
        with self.assertRaises(PermissionError):
            manager.set_stage(3)

    def test_assessment_rejects_a_lesson_outside_the_current_stage(self) -> None:
        manager = self._manager()
        with self.assertRaises(PermissionError):
            manager.assess_lesson(1, 0)

    def test_every_lesson_has_a_distinct_transfer_item_not_exposed_as_lesson_text(self) -> None:
        self.assertEqual(set(TRANSFER_EXAMS), {
            (stage, index)
            for stage, data in CURRICULUM.items()
            for index in range(len(data["lessons"]))
        })
        item_ids = set()
        for (stage, index), exam in TRANSFER_EXAMS.items():
            lesson = CURRICULUM[stage]["lessons"][index]
            training_pair = f"User: {lesson['prompt']}\nKAIN: {lesson['target']}\n"
            self.assertNotIn(exam["prompt"], training_pair)
            self.assertNotIn(exam["prompt"], lesson["prompt"])
            item_id = BrainManager._transfer_item_id(exam)
            self.assertNotIn(item_id, item_ids)
            item_ids.add(item_id)

    def test_assessment_uses_independent_transfer_prompt_and_answer_key(self) -> None:
        manager = self._manager()
        manager.brain_attempt = Mock(return_value="B")
        manager._save_progress = Mock()
        manager.current_stage = 0
        manager._stage_is_unlocked = Mock(return_value=True)
        result = manager.assess_lesson(0, 0)
        manager.brain_attempt.assert_called_once_with(TRANSFER_EXAMS[(0, 0)]["prompt"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["transfer_item_id"], BrainManager._transfer_item_id(TRANSFER_EXAMS[(0, 0)]))

    def test_auto_loop_can_check_transfer_without_recording_mastery_early(self) -> None:
        manager = self._manager()
        manager.brain_attempt = Mock(return_value="B")
        manager._save_progress = Mock()
        manager.current_stage = 0
        manager._stage_is_unlocked = Mock(return_value=True)
        result = manager.assess_lesson(0, 0, record_mastery=False)
        self.assertTrue(result["passed"])
        self.assertEqual(manager.verified_lessons, set())
        manager._save_progress.assert_not_called()

    def test_teach_correction_does_not_measure_loss_on_its_training_pair(self) -> None:
        manager = self._manager()
        prompt = CURRICULUM[0]["lessons"][0]["prompt"]
        target = CURRICULUM[0]["lessons"][0]["target"]

        class FakeBrain:
            tokenizer = SimpleNamespace(vocab_size=259)

            def feed_text(self, text, **_kwargs):
                self.trained_text = text
                return SimpleNamespace(steps=1, last_loss=0.5, tokens_trained=12,
                                       mean_metabolic_cost=None)

            def evaluate_loss(self, _text):
                raise AssertionError("training-pair loss must not be labelled held-out evidence")

            def save_checkpoint(self, _path):
                return None

        manager.brain = FakeBrain()
        manager.checkpoint_path = "candidate.pt"
        result = manager.teach_correction(prompt, target)
        self.assertFalse(result["mastery_proven"])
        self.assertFalse(result["transfer_assessed"])
        self.assertNotIn("held_out_loss_before", result)
        for exam in TRANSFER_EXAMS.values():
            self.assertNotIn(exam["prompt"], manager.brain.trained_text)

    def test_reserved_transfer_prompt_is_rejected_by_training_path(self) -> None:
        manager = self._manager()
        with self.assertRaisesRegex(ValueError, "reserved transfer-exam prompts"):
            manager.teach_correction(TRANSFER_EXAMS[(0, 0)]["prompt"], "B")

    def test_short_targets_do_not_match_inside_gibberish(self) -> None:
        self.assertTrue(BrainManager._answer_matches("A", "A"))
        self.assertTrue(BrainManager._answer_matches("B.", "B"))
        self.assertFalse(BrainManager._answer_matches("A ballase.", "A"))
        self.assertFalse(BrainManager._answer_matches("alphabet", "A"))

    def test_web_learning_rejects_unapproved_sources(self) -> None:
        class FakeSearch:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def text(self, *_args, **_kwargs):
                return [
                    {"title": "Unsafe", "href": "https://example.com/nope",
                     "body": "This looks long enough to pass a superficial snippet-only training check."},
                    {"title": "Approved", "href": "https://en.wikipedia.org/wiki/Alphabet",
                     "body": "An alphabet is a standardized set of letters used to write one or more languages."},
                ]

        # `ddgs` is an optional extra. The test uses a fake provider, so it
        # should remain runnable when that optional package is not installed.
        with patch("tutor_app.HAS_DDGS", True), patch("tutor_app.DDGS", return_value=FakeSearch(), create=True):
            text, items = fetch_web_facts("alphabet")
        self.assertEqual(len(items), 1)
        self.assertIn("wikipedia.org", items[0]["source"])
        self.assertNotIn("example.com", text)


if __name__ == "__main__":
    unittest.main()
