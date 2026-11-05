"""Pure validation tests for the parent-scoped desktop click workflow."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from desktop_actions import (
    HIGH_IMPACT, _wait_for_approved_window, high_impact_confirmation, ocr_controls,
    parse_click_target, parse_relative_point,
)


class DesktopPointTests(unittest.TestCase):
    def test_accepts_in_window_relative_coordinates(self) -> None:
        self.assertEqual(parse_relative_point("12, 34", 100, 80), (12, 34))

    def test_rejects_out_of_bounds_coordinates(self) -> None:
        for point in ("100,0", "0,80", "-1,2", "1.5,2", "1;2"):
            with self.subTest(point=point), self.assertRaises(ValueError):
                parse_relative_point(point, 100, 80)

    def test_ocr_controls_keep_only_bounded_words_with_boxes(self) -> None:
        controls = ocr_controls({
            "text": ["Open", "", "bad", "Save"],
            "conf": ["91", "0", "-1", "85"],
            "left": [10, 0, 0, 40], "top": [20, 0, 0, 30],
            "width": [30, 0, 10, 20], "height": [12, 0, 10, 10],
        })
        self.assertEqual(controls, [
            {"text": "Open", "left": 10, "top": 20, "width": 30, "height": 12},
            {"text": "Save", "left": 40, "top": 30, "width": 20, "height": 10},
        ])

    def test_numbered_ocr_target_resolves_to_box_center(self) -> None:
        controls = [{"text": "Save", "left": 40, "top": 30, "width": 20, "height": 10}]
        self.assertEqual(parse_click_target("#1", controls, 100, 80), (50, 35, "Save"))

    def test_click_target_rejects_missing_ocr_index_and_accepts_manual_point(self) -> None:
        self.assertEqual(parse_click_target("12, 34", [], 100, 80), (12, 34, "manual coordinate"))
        with self.assertRaises(ValueError):
            parse_click_target("#1", [], 100, 80)

    def test_submission_and_destructive_clicks_require_exact_confirmation(self) -> None:
        for action in ("Send this message", "Submit form", "Pay invoice", "Delete file", "Publish post",
                       "Share link", "Reserve a table", "Approve request", "Uninstall app"):
            with self.subTest(action=action):
                self.assertIsNotNone(HIGH_IMPACT.search(action))
        self.assertIsNone(HIGH_IMPACT.search("Open settings"))

    def test_ocr_target_alone_triggers_exact_side_effect_confirmation(self) -> None:
        self.assertEqual(
            high_impact_confirmation("click the selected control", "Delete"),
            "CONFIRM CLICK THE SELECTED CONTROL ON DELETE",
        )
        self.assertEqual(
            high_impact_confirmation("click the selected control", "Send"),
            "CONFIRM CLICK THE SELECTED CONTROL ON SEND",
        )
        self.assertIsNone(high_impact_confirmation("open settings", "Display"))

    def test_wait_for_focus_requires_the_approved_exact_window(self) -> None:
        window = SimpleNamespace(title="WhatsApp", left=10, top=10, width=800, height=600)
        pygetwindow = SimpleNamespace(getActiveWindow=lambda: window)
        with patch("desktop_actions.time.monotonic", side_effect=(0.0, 0.0)):
            found, title = _wait_for_approved_window(pygetwindow, "WhatsApp", "WhatsApp")
        self.assertIs(found, window)
        self.assertEqual(title, "WhatsApp")


if __name__ == "__main__":
    unittest.main(verbosity=2)
