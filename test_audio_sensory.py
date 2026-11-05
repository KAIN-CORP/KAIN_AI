"""Checks for honest held-out evaluation and checkpoint safety in speech training."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import json
import torch
import torch.nn as nn
import numpy as np

import audio_sensory as audio


class AudioEvaluationTests(unittest.TestCase):
    def test_labeled_audio_rejects_silence_nonfinite_and_out_of_range_samples(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-audio-qc-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            silence = np.zeros(audio.SAMPLE_RATE, dtype=np.float32)
            nonfinite = silence.copy()
            nonfinite[0] = np.nan
            too_loud = np.full(audio.SAMPLE_RATE, 1.2, dtype=np.float32)
            for samples, message in ((silence, "silent or too quiet"),
                                     (nonfinite, "NaN or infinite"),
                                     (too_loud, "normalized PCM range")):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    audio.save_labeled_clip(samples, "hello", manifest)
            self.assertFalse(manifest.exists())

    def test_labeled_audio_rejects_clips_outside_duration_bounds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-audio-duration-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            short = np.full(int(audio.SAMPLE_RATE * 0.4), 0.1, dtype=np.float32)
            long = np.full(int(audio.SAMPLE_RATE * 8.1), 0.1, dtype=np.float32)
            for samples in (short, long):
                with self.assertRaisesRegex(ValueError, "0.5 and 8 seconds"):
                    audio.save_labeled_clip(samples, "hello", manifest)
            self.assertFalse(manifest.exists())

    def test_labeled_audio_rejects_transcript_that_cannot_fit_ctc_frames(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-audio-ctc-length-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            clip = np.full(int(audio.SAMPLE_RATE * 0.5), 0.1, dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "CTC frame count"):
                audio.save_labeled_clip(clip, "abcdefghijklmnopqrst", manifest)
            self.assertFalse(manifest.exists())

    def test_ctc_frame_check_uses_exact_stft_floor_length_at_boundary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-audio-ctc-boundary-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            # 8,801 samples produce 56 STFT frames, then 14 encoder frames.
            clip = np.full(8801, 0.1, dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "CTC frame count"):
                audio.save_labeled_clip(clip, "abcdefghijklmno", manifest)
            self.assertFalse(manifest.exists())

    def test_clear_labeled_clip_is_saved_with_normalized_transcript(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-audio-good-clip-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            time = np.arange(audio.SAMPLE_RATE, dtype=np.float32) / audio.SAMPLE_RATE
            clip = 0.1 * np.sin(2 * np.pi * 220 * time)
            clip_path, text = audio.save_labeled_clip(clip, " HELLO   WORLD! ", manifest)
            self.assertTrue(clip_path.is_file())
            self.assertEqual(text, "hello world!")
            self.assertEqual(audio.load_examples(manifest), [(clip_path, "hello world!")])

    def test_duplicate_transcripts_never_cross_the_validation_split(self) -> None:
        examples = [(Path(f"{index}.wav"), phrase) for index, phrase in enumerate(
            ["hello there", "hello there", "good morning", "good morning", "thank you", "see you"])]

        training, validation = audio.split_by_transcript(examples, seed=7)

        self.assertTrue(training)
        self.assertTrue(validation)
        self.assertFalse({text for _, text in training} & {text for _, text in validation})
        self.assertEqual((training, validation), audio.split_by_transcript(examples, seed=7))

    def test_one_phrase_cannot_form_an_unseen_phrase_validation_set(self) -> None:
        examples = [(Path(f"{index}.wav"), "same phrase") for index in range(5)]
        with self.assertRaisesRegex(ValueError, "2 distinct transcripts"):
            audio.split_by_transcript(examples)

    def test_only_finite_strict_held_out_improvement_is_accepted(self) -> None:
        self.assertTrue(audio.validation_improved(0.8, 0.7))
        for before, after in ((0.7, 0.8), (0.7, 0.7), (float("nan"), 0.2), (0.5, float("inf"))):
            self.assertFalse(audio.validation_improved(before, after))

    def test_regressing_training_keeps_existing_checkpoint_bytes(self) -> None:
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.scores = nn.Parameter(torch.zeros(1, 1, len(audio.ALPHABET) + 1))

            def forward(self, _specs, lengths):
                logits = self.scores.expand(3, len(lengths), -1).log_softmax(-1)
                return logits, torch.full_like(lengths, 3)

        with tempfile.TemporaryDirectory(prefix="kain-audio-regression-") as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            words = ["amber", "birch", "cobalt", "dawn", "ember"]
            rows = [{"file": f"{i}.wav", "text": f"phrase {words[i]}"} for i in range(5)]
            manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            checkpoint = root / "speech.pt"
            torch.save({"format_version": audio.CHECKPOINT_VERSION,
                        "model": TinyModel().state_dict()}, checkpoint)
            previous_bytes = checkpoint.read_bytes()
            examples = [(root / row["file"], row["text"]) for row in rows]
            fake_batch = (torch.zeros(1, 1, 201, 12), torch.tensor([12]),
                          torch.tensor([audio.CHAR_TO_ID["a"]]), torch.tensor([1]))

            with (patch.object(audio, "load_examples", return_value=examples),
                  patch.object(audio, "collate", return_value=fake_batch),
                  patch.object(audio, "CharacterSpeechModel", TinyModel),
                  patch.object(audio, "character_error_rate", side_effect=[0.2, 0.4])):
                before, after = audio.train(checkpoint, epochs=1, batch_size=8, device_name="cpu")

            self.assertEqual((before, after), (0.2, 0.4))
            self.assertEqual(checkpoint.read_bytes(), previous_bytes)

    def test_improved_training_saves_checkpoint(self) -> None:
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.scores = nn.Parameter(torch.zeros(1, 1, len(audio.ALPHABET) + 1))

            def forward(self, _specs, lengths):
                logits = self.scores.expand(3, len(lengths), -1).log_softmax(-1)
                return logits, torch.full_like(lengths, 3)

        with tempfile.TemporaryDirectory(prefix="kain-audio-improvement-") as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            words = ["amber", "birch", "cobalt", "dawn", "ember"]
            rows = [{"file": f"{i}.wav", "text": f"phrase {words[i]}"} for i in range(5)]
            manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            checkpoint = root / "speech.pt"
            examples = [(root / row["file"], row["text"]) for row in rows]
            fake_batch = (torch.zeros(1, 1, 201, 12), torch.tensor([12]),
                          torch.tensor([audio.CHAR_TO_ID["a"]]), torch.tensor([1]))

            with (patch.object(audio, "load_examples", return_value=examples),
                  patch.object(audio, "collate", return_value=fake_batch),
                  patch.object(audio, "CharacterSpeechModel", TinyModel),
                  patch.object(audio, "character_error_rate", side_effect=[0.8, 0.5])):
                before, after = audio.train(checkpoint, epochs=1, batch_size=8, device_name="cpu")

            self.assertEqual((before, after), (0.8, 0.5))
            self.assertTrue(checkpoint.is_file())
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(payload["format_version"], audio.CHECKPOINT_VERSION)


if __name__ == "__main__":
    unittest.main()
