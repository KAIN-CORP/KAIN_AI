"""Tests for the restricted coding grader and held-out transfer cases."""

from __future__ import annotations

import unittest

from coding_assessment import TASKS, UnsafeCode, SafeFunction, score_solution, score_transfer


REFERENCE = {
    "add": "def add(a, b):\n    return a + b",
    "is_even": "def is_even(n):\n    return n % 2 == 0",
    "clamp": "def clamp(value, low, high):\n    return min(max(value, low), high)",
    "average": "def average(values):\n    if not values:\n        return None\n    return sum(values) / len(values)",
    "max_of_three": "def max_of_three(a, b, c):\n    return max(a, b, c)",
    "sum_to_n": "def sum_to_n(n):\n    total = 0\n    for i in range(1, n + 1):\n        total = total + i\n    return total",
    "count_positive": "def count_positive(values):\n    count = 0\n    for value in values:\n        if value > 0:\n            count = count + 1\n    return count",
}


class CodingAssessmentTests(unittest.TestCase):
    def test_reference_functions_pass_core_and_unseen_transfer_suites(self) -> None:
        for task in TASKS:
            with self.subTest(task=task.name):
                self.assertTrue(score_solution(REFERENCE[task.name], task)[0])
                self.assertTrue(score_transfer(REFERENCE[task.name], task)[0])

    def test_memorized_add_examples_fail_transfer_suite(self) -> None:
        memorized = (
            "def add(a, b):\n"
            "    if a == 2 and b == 3: return 5\n"
            "    if a == -4 and b == 11: return 7\n"
            "    return 0"
        )
        add_task = next(task for task in TASKS if task.name == "add")
        self.assertTrue(score_solution(memorized, add_task)[0])
        passed, report = score_transfer(memorized, add_task)
        self.assertFalse(passed)
        self.assertIn("case 1", report)

    def test_unsafe_programming_constructs_are_rejected(self) -> None:
        with self.assertRaises(UnsafeCode):
            SafeFunction("def add(a, b):\n    import os\n    return 0", "add")
        with self.assertRaises(UnsafeCode):
            SafeFunction("def add(a, b):\n    while True: pass\n    return 0", "add")

    def test_for_loop_iteration_and_runtime_budgets_are_enforced(self) -> None:
        too_many_range = SafeFunction(
            "def sum_to_n(n):\n    total = 0\n    for i in range(1001):\n        total = total + i\n    return total",
            "sum_to_n",
        )
        with self.assertRaisesRegex(UnsafeCode, "exceeds 1000 iterations"):
            too_many_range(0)

        nested = SafeFunction(
            "def count_positive(values):\n    total = 0\n    for i in range(1000):\n"
            "        for j in range(1000):\n            total = total + 1\n    return total",
            "count_positive",
        )
        with self.assertRaisesRegex(UnsafeCode, "execution budget exceeded"):
            nested([])

    def test_range_cannot_be_called_outside_a_for_loop(self) -> None:
        with self.assertRaises(UnsafeCode):
            SafeFunction("def sum_to_n(n):\n    return sum(range(n))", "sum_to_n")


if __name__ == "__main__":
    unittest.main()
