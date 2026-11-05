from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tutor_bridge import Config, Curriculum, RelationalPuzzleGenerator, Subject, Tutor


class RelationalTutorTests(unittest.TestCase):
    def test_generator_is_repeatable_and_exercises_four_relation_families(self) -> None:
        generator = RelationalPuzzleGenerator()
        lessons = [generator.generate(index, phase=0) for index in range(4)]
        self.assertEqual(lessons, [generator.generate(index, phase=0) for index in range(4)])
        self.assertEqual({lesson.family for lesson in lessons}, {
            "forward mapping", "inverse mapping", "tree relation", "variable dependency"
        })
        self.assertEqual(lessons[0].answer, "B")
        self.assertEqual(lessons[1].answer, "B")
        self.assertEqual(lessons[2].answer, "E")
        self.assertEqual(lessons[3].answer, "5")

    def test_relational_tutor_teaches_offline_without_advancing_foundation_topic(self) -> None:
        class FakeBrain:
            def __init__(self):
                self.feeds = []

            def feed_text(self, text, epochs=1, domain="default"):
                self.feeds.append((text, epochs, domain))
                return SimpleNamespace(steps=1, mean_metabolic_cost=0.125)

        config = Config(lesson_epochs=1, lesson_source="relational")
        subject = Subject("language and perception", ["letter"], {0: ["letters"]})
        curriculum = Curriculum(config, [subject])
        brain = FakeBrain()
        tutor = Tutor(brain, config, curriculum, enabled={"text"})
        tutor.gateway.search = AsyncMock(side_effect=AssertionError("offline source must not search"))

        accepted = asyncio.run(tutor.teach_once())

        self.assertEqual(accepted, 1)
        self.assertEqual(len(brain.feeds), 1)
        self.assertIn("Q:R(A)=", brain.feeds[0][0])
        self.assertEqual(subject.lessons_in_phase, 1)
        self.assertEqual(subject.topic_cursor, 0)
        self.assertEqual(curriculum.state["relational_puzzle_index"], 1)
        tutor.gateway.search.assert_not_awaited()

    def test_web_source_requires_explicit_selection(self) -> None:
        self.assertEqual(Config().lesson_source, "relational")
        with self.assertRaises(ValueError):
            Config(lesson_source="unknown")


if __name__ == "__main__":
    unittest.main()
