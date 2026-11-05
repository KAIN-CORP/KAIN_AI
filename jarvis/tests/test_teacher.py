from pathlib import Path
import unittest

from teacher.curriculum import CURRICULUM, next_stage
from teacher.engineer import _advised_lr, diagnose, stalled_for_three_rounds
from teacher.mix_real_data import mix_data
from teacher.quality_filter import filter_samples
from teacher.weakness_finder import find_weak_topics, group_errors


class TeacherTests(unittest.TestCase):
    def test_curriculum_has_nine_ordered_stages(self) -> None:
        self.assertEqual([stage.number for stage in CURRICULUM], list(range(1, 10)))
        self.assertEqual(next_stage({1: 90}).number, 2)

    def test_topic_catalog_has_more_than_one_thousand_topics(self) -> None:
        topics = Path(__file__).resolve().parents[1] / "teacher" / "topics.txt"
        self.assertGreaterEqual(len(topics.read_text(encoding="utf-8").splitlines()), 1000)

    def test_synthetic_fraction_never_exceeds_half(self) -> None:
        mixed = mix_data(["human"] * 10, ["generated"] * 30)
        self.assertEqual(mixed.count("generated"), 10)
        capped = mix_data(["human text " * 2], ["generated " * 20])
        self.assertEqual(len(capped), 1)
        self.assertEqual(mix_data([], ["generated"]), [])

    def test_quality_filter_deduplicates_and_error_groups(self) -> None:
        samples = ["A sufficiently long sample about safety.", "A sufficiently long sample about safety.", "tiny"]
        self.assertEqual(len(filter_samples(samples)), 1)
        self.assertEqual(find_weak_topics({"math": 40}), ["math"])
        groups = group_errors([{"error_type": "bad_math_step", "answer": "wrong"}])
        self.assertEqual(len(groups["bad_math_step"]), 1)

    def test_engineer_only_accepts_bounded_learning_rate_and_stops_after_three_rejections(self) -> None:
        lr, _ = _advised_lr('{"change":{"lr":0.0001},"reason":"loss spike"}', 0.0003)
        self.assertEqual(lr, 0.0001)
        rejected = [{"decision": "rejected"}] * 3
        self.assertTrue(stalled_for_three_rounds(rejected))
        self.assertFalse(stalled_for_three_rounds(rejected[:2]))

    def test_engineer_detects_overfitting(self) -> None:
        observations = {"train_log": [{"train_loss": "1.0", "val_loss": "3.0"}], "errors": ""}
        self.assertIn("memorizing", diagnose(observations))

    def test_training_accepts_a_time_budget(self) -> None:
        import inspect
        from training.train import train
        self.assertIn("max_hours", inspect.signature(train).parameters)

    def test_engineer_experiment_accepts_a_fixed_exam_grader(self) -> None:
        import inspect
        from teacher.engineer import run_round
        self.assertIn("exam_grader", inspect.signature(run_round).parameters)


if __name__ == "__main__":
    unittest.main()
