"""Tests for KAIN's explicit local train/validation/test manifest."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dataset_manifest import build_manifest, load_manifest


class DatasetManifestTests(unittest.TestCase):
    @staticmethod
    def _build(train, validation, test, output, seed=None):
        return build_manifest(train, validation, test, output, seed=seed,
                              license_id="CC0-1.0", provenance="self-generated test fixture")

    def _sources(self, directory: Path) -> tuple[Path, Path, Path]:
        paths = (directory / "train.txt", directory / "validation.txt", directory / "test.txt")
        for path, value in zip(paths, ("Train text.\n", "Validation text.\n", "Sealed test text.\n")):
            path.write_text(value, encoding="utf-8")
        return paths

    def test_build_and_load_manifest_with_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation, test = self._sources(root)
            manifest_path = self._build([train], [validation], [test], root / "manifest.json", seed=17)
            loaded = load_manifest(manifest_path)
            self.assertEqual(loaded.train, (train.resolve(),))
            self.assertEqual(loaded.validation, (validation.resolve(),))
            self.assertEqual(loaded.test, (test.resolve(),))
            self.assertEqual(loaded.seed, 17)
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(data["unit_of_split"], "whole_file")
            self.assertEqual(data["counts"]["test"]["files"], 1)
            for split in data["splits"].values():
                for record in split:
                    self.assertEqual(record["license"], "CC0-1.0")
                    self.assertTrue(record["provenance"])

    def test_duplicate_normalized_content_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation, test = self._sources(root)
            test.write_text("  TRAIN   TEXT. ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate normalized document"):
                self._build([train], [validation], [test], root / "manifest.json")

    def test_manifest_refuses_changed_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation, test = self._sources(root)
            manifest = self._build([train], [validation], [test], root / "manifest.json")
            test.write_text("changed after approval", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed since it was recorded"):
                load_manifest(manifest)

    def test_all_three_splits_are_required(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation, test = self._sources(root)
            with self.assertRaisesRegex(ValueError, "each contain at least one file"):
                self._build([train], [validation], [], root / "manifest.json")

    def test_manifest_output_cannot_overwrite_a_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation, test = self._sources(root)
            with self.assertRaisesRegex(ValueError, "must not overwrite a corpus source"):
                self._build([train], [validation], [test], train)
            self.assertEqual(train.read_text(encoding="utf-8"), "Train text.\n")

    def test_missing_manifest_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "cannot read dataset manifest"):
                load_manifest(Path(temporary) / "missing.json")

    def test_manifest_build_requires_license_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation, test = self._sources(root)
            with self.assertRaisesRegex(ValueError, "license identifier"):
                build_manifest([train], [validation], [test], root / "manifest.json")

    def test_loading_rejects_removed_license_or_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation, test = self._sources(root)
            manifest = self._build([train], [validation], [test], root / "manifest.json")
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            del payload["splits"]["train"][0]["license"]
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing license metadata"):
                load_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
