"""Tests for consented in-session training from human-corrected speech clips."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from live_assessment import train_audio_corrections_if_ready


class LiveAudioCorrectionTests(unittest.TestCase):
    def test_training_waits_for_five_clips_and_two_distinct_phrases(self) -> None:
        examples = [(Path(f"{i}.wav"), "hello") for i in range(4)]
        with patch("audio_sensory.load_examples", return_value=examples), \
             patch("live_assessment.ask_permission") as ask, \
             patch("audio_sensory.train") as train:
            result = train_audio_corrections_if_ready(Path("speech.pt"))

        self.assertIsNone(result)
        ask.assert_not_called()
        train.assert_not_called()

    def test_user_declining_training_keeps_saved_examples_and_checkpoint(self) -> None:
        examples = [(Path(f"{i}.wav"), "hello" if i < 3 else "good morning") for i in range(5)]
        with patch("audio_sensory.load_examples", return_value=examples), \
             patch("live_assessment.ask_permission", return_value=False), \
             patch("audio_sensory.train") as train:
            result = train_audio_corrections_if_ready(Path("speech.pt"))

        self.assertIsNone(result)
        train.assert_not_called()

    def test_only_heldout_improvement_activates_new_learned_asr_model(self) -> None:
        examples = [(Path(f"{i}.wav"), "hello" if i < 3 else "good morning") for i in range(5)]
        model = (object(), "cpu")
        with patch("audio_sensory.load_examples", return_value=examples), \
             patch("live_assessment.ask_permission", return_value=True), \
             patch("audio_sensory.train", return_value=(0.9, 0.7)) as train, \
             patch("audio_sensory.load_model", return_value=model) as load:
            result = train_audio_corrections_if_ready(Path("speech.pt"))

        self.assertIs(result, model)
        train.assert_called_once_with(Path("speech.pt"), epochs=10, batch_size=4)
        load.assert_called_once_with(Path("speech.pt"))

    def test_non_improvement_does_not_activate_or_load_checkpoint(self) -> None:
        examples = [(Path(f"{i}.wav"), "hello" if i < 3 else "good morning") for i in range(5)]
        with patch("audio_sensory.load_examples", return_value=examples), \
             patch("live_assessment.ask_permission", return_value=True), \
             patch("audio_sensory.train", return_value=(0.7, 0.7)), \
             patch("audio_sensory.load_model") as load:
            result = train_audio_corrections_if_ready(Path("speech.pt"))

        self.assertIsNone(result)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
