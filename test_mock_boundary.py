"""Verify sensor and desktop entry points stop before real I/O."""

from __future__ import annotations

from pathlib import Path

import audio_sensory
import desktop_actions
import live_assessment


def test_microphone_and_live_voice_entry_points_are_mock_only(monkeypatch, capsys, tmp_path) -> None:
    def no_prompt(*args, **kwargs):
        raise AssertionError("mock-only access must not prompt or access hardware")

    monkeypatch.setattr("builtins.input", no_prompt)
    assert audio_sensory.collect_lessons(1, 1.0) is None
    assert audio_sensory.listen(tmp_path / "missing.pt", 1.0) is None
    assert live_assessment.run_audio_checks() is None
    assert live_assessment.run_voice(Path("missing.pt"), Path("results.jsonl"), 10, "tiny", Path("speech.pt")) is None
    output = capsys.readouterr().out
    assert output.count("[MOCK]") == 4
    assert "no real device or sensor was opened" in output


def test_camera_and_desktop_entry_points_are_mock_only(monkeypatch, capsys, tmp_path) -> None:
    def no_prompt(*args, **kwargs):
        raise AssertionError("mock-only access must not prompt or access hardware")

    monkeypatch.setattr("builtins.input", no_prompt)
    assert live_assessment.run_camera_check() is None
    assert live_assessment.run_vision_assessment(
        Path("missing.pt"), tmp_path / "vision.jsonl", None, True
    ) is None
    assert desktop_actions.click_in_approved_window("Browser", tmp_path / "clicks.jsonl") is False
    assert desktop_actions.draft_to_window(None, "draft", "Browser", tmp_path / "drafts.jsonl") is False
    output = capsys.readouterr().out
    assert output.count("[MOCK]") == 4
    assert not (tmp_path / "clicks.jsonl").exists()
    assert not (tmp_path / "drafts.jsonl").exists()
