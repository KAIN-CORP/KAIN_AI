"""Checks for persisted, human-corrected visual lessons and replay."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
from PIL import Image, ImageDraw

import vision_sensory as vision


class VisionLessonTests(unittest.TestCase):
    def test_supported_synthetic_primitives_pass_input_scope_gate(self) -> None:
        images, _, _ = vision.make_batch(128, vision.random.Random(123))
        for tensor in images:
            image = Image.fromarray((tensor.permute(1, 2, 0).numpy() * 255).astype("uint8"))
            accepted, reason = vision.primitive_input_scope(image)
            self.assertTrue(accepted, reason)

    def test_blank_or_plain_gray_images_are_rejected_before_prediction(self) -> None:
        class NeverCalled(nn.Module):
            def forward(self, _images):
                raise AssertionError("out-of-scope image must not reach the classifier")

        for image in (Image.new("RGB", (64, 64), (0, 0, 0)),
                      Image.new("RGB", (64, 64), (128, 128, 128))):
            prediction = vision.predict_image(NeverCalled(), image, torch.device("cpu"))
            self.assertFalse(prediction.in_scope)
            self.assertEqual((prediction.shape, prediction.color), ("unknown", "unknown"))
            self.assertIn("cannot classify", prediction.to_text())

    def test_low_chroma_striped_image_is_rejected_as_out_of_scope(self) -> None:
        image = Image.new("RGB", (64, 64), (125, 125, 125))
        draw = ImageDraw.Draw(image)
        for y in range(0, 64, 8):
            draw.rectangle((0, y, 63, y + 3), fill=(80 + y * 2, 90 + y, 100))
        accepted, reason = vision.primitive_input_scope(image)
        self.assertFalse(accepted)
        self.assertTrue(reason)

    def test_labeled_image_round_trips_through_local_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-vision-lessons-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            source = Image.new("RGB", (24, 16), (220, 45, 45))

            path = vision.save_labeled_image(source, "circle", "red", manifest)
            lessons = vision.load_labeled_images(manifest)

            self.assertTrue(path.is_file())
            self.assertEqual(len(lessons), 1)
            self.assertEqual(lessons[0][1:], ("circle", "red"))
            self.assertEqual(lessons[0][0].size, (vision.IMAGE_SIZE, vision.IMAGE_SIZE))

    def test_loader_caps_replay_memory_to_recent_lessons(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-vision-cap-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            for shade in (40, 100, 180):
                vision.save_labeled_image(Image.new("RGB", (8, 8), (shade, shade, shade)),
                                          "circle", "red", manifest)
            self.assertEqual(len(vision.load_labeled_images(manifest, max_examples=2)), 2)

    def test_latest_correction_replaces_conflicting_label_for_identical_pixels(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-vision-relabel-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            image = Image.new("RGB", (24, 24), (90, 100, 110))
            vision.save_labeled_image(image, "circle", "red", manifest)
            vision.save_labeled_image(image, "square", "blue", manifest)

            lessons = vision.load_labeled_images(manifest)

            self.assertEqual(len(lessons), 1)
            self.assertEqual(lessons[0][1:], ("square", "blue"))

    def test_invalid_labels_are_not_saved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-vision-invalid-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            with self.assertRaises(ValueError):
                vision.save_labeled_image(Image.new("RGB", (8, 8)), "unknown", "red", manifest)
            self.assertFalse(manifest.exists())

    def test_manifest_paths_cannot_load_images_outside_lesson_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-vision-path-guard-") as tmp:
            root = Path(tmp)
            lesson_dir = root / "lessons"
            lesson_dir.mkdir()
            outside = root / "secret.png"
            Image.new("RGB", (8, 8)).save(outside)
            manifest = lesson_dir / "manifest.jsonl"
            manifest.write_text(json.dumps({"file": "../secret.png", "shape": "circle", "color": "red"}),
                                encoding="utf-8")

            self.assertEqual(vision.load_labeled_images(manifest), [])

    def test_saved_human_labeled_images_are_batched_for_future_replay(self) -> None:
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.shape = nn.Parameter(torch.zeros(len(vision.SHAPES)))
                self.color = nn.Parameter(torch.zeros(len(vision.COLORS)))
                self.batch_sizes: list[int] = []

            def forward(self, images):
                self.batch_sizes.append(len(images))
                return self.shape.expand(len(images), -1), self.color.expand(len(images), -1)

        model = TinyModel()
        replay = [(Image.new("RGB", (20, 20), (x, 0, 0)), "circle", "red") for x in (80, 120, 160)]
        with patch.object(vision, "evaluate_synthetic", side_effect=[(0.5, 0.5), (0.5, 0.5)]), \
             patch.object(vision, "save_checkpoint"):
            accepted, _, _, real_validation = vision.teach_labeled_image(
                model, Image.new("RGB", (20, 20)), "square", "blue", torch.device("cpu"),
                Path("ignored.pt"), steps=1, replay_batch_size=4, replay_examples=replay,
            )

        self.assertTrue(accepted)
        self.assertIsNone(real_validation)  # fewer than five archived unique images
        self.assertIn(4, model.batch_sizes)  # 1 current correction + 3 archived lessons
        self.assertEqual(model.batch_sizes.count(4), 2)  # human replay batch and synthetic replay batch

    def test_real_image_holdout_split_has_no_pixel_overlap(self) -> None:
        examples = [(Image.new("RGB", (20, 20), (shade, shade, shade)), "circle", "red")
                    for shade in (10, 30, 50, 70, 90, 110, 130, 150, 170, 190)]

        training, validation = vision.split_real_labeled_examples(examples, seed=7)

        train_pixels = {vision.hashlib.sha256(image.tobytes()).hexdigest() for image, _, _ in training}
        valid_pixels = {vision.hashlib.sha256(image.tobytes()).hexdigest() for image, _, _ in validation}
        self.assertTrue(training)
        self.assertTrue(validation)
        self.assertFalse(train_pixels & valid_pixels)
        self.assertEqual((training, validation), vision.split_real_labeled_examples(examples, seed=7))

    def test_real_image_regression_rejects_checkpoint_update(self) -> None:
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.shape = nn.Parameter(torch.zeros(len(vision.SHAPES)))
                self.color = nn.Parameter(torch.zeros(len(vision.COLORS)))

            def forward(self, images):
                return self.shape.expand(len(images), -1), self.color.expand(len(images), -1)

        model = TinyModel()
        archived = [(Image.new("RGB", (20, 20), (shade, 0, 0)), "circle", "red")
                    for shade in (10, 30, 50, 70, 90)]
        with (patch.object(vision, "evaluate_synthetic", side_effect=[(0.9, 0.9), (0.9, 0.9)]),
              patch.object(vision, "evaluate_labeled_images", side_effect=[(1.0, 1.0), (0.0, 1.0)]),
              patch.object(vision, "save_checkpoint") as save_checkpoint):
            accepted, _, _, real_after = vision.teach_labeled_image(
                model, Image.new("RGB", (20, 20), (200, 0, 0)), "square", "blue",
                torch.device("cpu"), Path("ignored.pt"), steps=1, replay_batch_size=4,
                replay_examples=archived,
            )

        self.assertFalse(accepted)
        self.assertEqual(real_after, (0.0, 1.0))
        save_checkpoint.assert_not_called()

    def test_resumed_synthetic_training_keeps_checkpoint_after_regression(self) -> None:
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.shape = nn.Parameter(torch.zeros(len(vision.SHAPES)))
                self.color = nn.Parameter(torch.zeros(len(vision.COLORS)))

            def forward(self, images):
                return (self.shape.expand(len(images), -1), self.color.expand(len(images), -1))

        with tempfile.TemporaryDirectory(prefix="kain-vision-guard-") as tmp:
            checkpoint = Path(tmp) / "vision.pt"
            checkpoint.write_bytes(b"previous-vision-checkpoint")
            previous_bytes = checkpoint.read_bytes()
            model = TinyModel()
            batch = (torch.zeros(4, 3, vision.IMAGE_SIZE, vision.IMAGE_SIZE),
                     torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
            with (patch.object(vision, "load_model", return_value=model),
                  patch.object(vision, "make_batch", return_value=batch),
                  patch.object(vision, "evaluate_synthetic", side_effect=[(0.95, 1.0), (0.70, 1.0)])):
                after = vision.train_model(checkpoint, steps=1, batch_size=4, device_name="cpu")

            self.assertEqual(after, (0.70, 1.0))
            self.assertEqual(checkpoint.read_bytes(), previous_bytes)


if __name__ == "__main__":
    unittest.main()
