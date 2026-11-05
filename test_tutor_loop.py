"""Tests for bounded tutor decisions; mock student tests do not test model learning."""

from __future__ import annotations

import csv
import json

from tutor.teaching_by_ai import LearnableMockStudent, MockTeacher, Topic, TutorLoop, digest, fresh_quiz, score_quiz


def test_mock_student_masters_learnable_topic_after_two_fresh_quizzes(tmp_path) -> None:
    topic = Topic("color fact blue", "blue", lessons_per_round=8, max_rounds=4)
    report = TutorLoop(LearnableMockStudent(), MockTeacher(), tmp_path, [topic],
                       quiz_size=10, final_exam_size=100).run()
    assert report["mastery"][topic.name]["status"] == "MASTERED"
    assert report["final_exam"]["questions"] >= 100
    assert report["final_exam"]["score"] == 1.0
    assert (tmp_path / "mastery_progress.png").is_file()


def test_impossible_student_stops_at_max_rounds(tmp_path) -> None:
    topic = Topic("color fact blue", "blue", lessons_per_round=2, max_rounds=2)
    report = TutorLoop(LearnableMockStudent(impossible=True), MockTeacher(), tmp_path, [topic],
                       quiz_size=3, final_exam_size=100).run()
    assert report["mastery"][topic.name]["status"] == "NOT_MASTERED"
    with (tmp_path / "tutor_log.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_quiz_hashes_never_overlap_training_or_earlier_quizzes(tmp_path) -> None:
    topic = Topic("color fact blue", "blue", lessons_per_round=3)
    loop = TutorLoop(LearnableMockStudent(), MockTeacher(), tmp_path, [topic], quiz_size=4)
    first = fresh_quiz(topic, 4, 1, set())
    seen = {digest(q) for q, _ in first}
    first_hashes = set(seen)
    second = fresh_quiz(topic, 4, 2, seen)
    assert first_hashes.isdisjoint({digest(q) for q, _ in second})
    result = loop.run()
    assert set(result["training_question_hashes"]).isdisjoint(result["quiz_question_hashes"])
    assert set(result["training_question_hashes"]).isdisjoint(result["final_exam"]["question_hashes"])
    assert set(result["quiz_question_hashes"]).isdisjoint(result["final_exam"]["question_hashes"])


def test_scorer_only_calls_student_and_not_teacher() -> None:
    class CountingStudent(LearnableMockStudent):
        calls = 0
        def answer(self, question: str) -> str:
            self.calls += 1
            return super().answer(question)

    class CountingTeacher(MockTeacher):
        calls = 0
        def write_lessons(self, *args, **kwargs):
            self.calls += 1
            return super().write_lessons(*args, **kwargs)

    student, teacher = CountingStudent(), CountingTeacher()
    teacher.write_lessons(Topic("color fact blue", "blue"), 1)
    calls_before = teacher.calls
    score_quiz(student, [("fresh prompt color fact blue", "wrong")])
    assert student.calls == 1
    assert teacher.calls == calls_before


def test_loop_saves_round_state_and_resumes_after_a_pause(tmp_path) -> None:
    topic = Topic("color fact blue", "blue", lessons_per_round=4, max_rounds=4)
    student = LearnableMockStudent()
    first = TutorLoop(student, MockTeacher(), tmp_path, [topic], quiz_size=3,
                      final_exam_size=100).run(rounds_limit=1)
    assert first["status"] == "PAUSED"
    state = json.loads((tmp_path / "data" / "tutor" / "loop_state.json").read_text(encoding="utf-8"))
    assert state["round"] == 1
    resumed = TutorLoop(student, MockTeacher(), tmp_path, [topic], quiz_size=3,
                        final_exam_size=100).run(resume=True)
    assert resumed["mastery"][topic.name]["status"] == "MASTERED"


def test_later_training_replays_earlier_mastered_topic(tmp_path) -> None:
    class ReviewTrackingStudent(LearnableMockStudent):
        saw_review = False
        def train(self, examples, steps):
            self.saw_review |= any("color fact blue" in example.question for example in examples)
            return super().train(examples, steps)

    topics = [
        Topic("color fact blue", "blue", lessons_per_round=8, max_rounds=3),
        Topic("arithmetic fact two plus two", "4", lessons_per_round=8, max_rounds=3),
    ]
    student = ReviewTrackingStudent()
    TutorLoop(student, MockTeacher(), tmp_path, topics, quiz_size=3,
              final_exam_size=100).run()
    assert student.saw_review


def test_regression_check_sends_forgotten_topic_back_with_bounded_rounds(tmp_path) -> None:
    class ForgettingStudent(LearnableMockStudent):
        arithmetic_rounds = 0
        def train(self, examples, steps):
            # Simulate catastrophic forgetting by keeping only the last lesson answer.
            answer = examples[-1].answer
            if answer == "4":
                self.arithmetic_rounds += 1
                self.known = {"not-yet"} if self.arithmetic_rounds == 1 else {"4"}
            else:
                self.known = {answer}
            return steps

        def answer(self, question):
            if self.impossible:
                return "unknown"
            if "color fact blue" in question:
                return "blue" if "blue" in self.known else "unknown"
            if "arithmetic fact two plus two" in question:
                return "4" if "4" in self.known else "unknown"
            return "unknown"

    topics = [
        Topic("color fact blue", "blue", lessons_per_round=8, max_rounds=3),
        Topic("arithmetic fact two plus two", "4", lessons_per_round=8, max_rounds=3),
    ]
    report = TutorLoop(ForgettingStudent(), MockTeacher(), tmp_path, topics,
                       quiz_size=3, final_exam_size=100).run()
    with (tmp_path / "tutor_log.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert any(row["topic"] == "regression:color fact blue" for row in rows)
    assert report["mastery"]["color fact blue"]["status"] == "NOT_MASTERED"
    assert report["final_exam"]["questions"] >= 100
    state = json.loads((tmp_path / "data" / "tutor" / "loop_state.json").read_text(encoding="utf-8"))
    assert all(value <= topic.max_rounds for topic, value in
               ((next(t for t in topics if t.name == name), used)
                for name, used in state["rounds_used"].items()))
