"""Prove the training input is streamed and sealed splits stay disjoint."""

from pathlib import Path
import tempfile

from dataset_manifest import build_manifest, load_manifest
from streaming import expand_paths, iter_file_segments
from training.build_demo_corpus import LICENSE, PROVENANCE, build_demo_corpus


def test_manifest_streams_only_training_documents_and_keeps_splits_disjoint() -> None:
    with tempfile.TemporaryDirectory(prefix="kain-data-pipeline-") as temporary:
        root = Path(temporary)
        train_a = root / "train_a.txt"
        train_b = root / "train_b.txt"
        validation = root / "validation.txt"
        sealed_test = root / "sealed_test.txt"
        train_a.write_text("TRAIN_ALPHA " * 250, encoding="utf-8")
        train_b.write_text("TRAIN_BETA " * 250, encoding="utf-8")
        validation.write_text("VALIDATION_ONLY " * 80, encoding="utf-8")
        sealed_test.write_text("SEALED_TEST_ONLY " * 80, encoding="utf-8")

        manifest = build_manifest(
            [train_a, train_b], [validation], [sealed_test], root / "manifest.json", seed=41,
            license_id="CC0-1.0", provenance="self-generated pipeline fixture",
        )
        loaded = load_manifest(manifest)
        train_paths = set(loaded.train)
        validation_paths = set(loaded.validation)
        test_paths = set(loaded.test)
        assert train_paths.isdisjoint(validation_paths)
        assert train_paths.isdisjoint(test_paths)
        assert validation_paths.isdisjoint(test_paths)

        observed_training = {Path(path).resolve() for path in expand_paths([str(path) for path in loaded.train])}
        assert observed_training == train_paths
        streamed_text = "".join(
            segment
            for path in loaded.train
            for segment, _, _ in iter_file_segments(str(path), chunk_chars=1_000)
        )
        assert "TRAIN_ALPHA" in streamed_text
        assert "TRAIN_BETA" in streamed_text
        assert "VALIDATION_ONLY" not in streamed_text
        assert "SEALED_TEST_ONLY" not in streamed_text


def test_file_streaming_reassembles_large_utf8_text_in_order() -> None:
    sample = "café Ω — KAIN streams words in order.\n" * 200
    with tempfile.TemporaryDirectory(prefix="kain-stream-proof-") as temporary:
        source = Path(temporary) / "large.txt"
        source.write_text(sample, encoding="utf-8")
        segments = list(iter_file_segments(str(source), chunk_chars=1_000))

    assert len(segments) > 1
    assert segments[0][1] is True
    assert segments[-1][2] is True
    assert "".join(segment for segment, _, _ in segments) == sample


def test_project_demo_corpus_records_license_and_provenance(tmp_path) -> None:
    train, validation, sealed_test, manifest_path = build_demo_corpus(tmp_path / "cc0")
    loaded = load_manifest(manifest_path)
    assert loaded.train == (train.resolve(),)
    assert loaded.validation == (validation.resolve(),)
    assert loaded.test == (sealed_test.resolve(),)
    import json
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    for split_records in payload["splits"].values():
        for record in split_records:
            assert record["license"] == LICENSE
            assert record["provenance"] == PROVENANCE
