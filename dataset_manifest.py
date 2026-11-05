"""Build and verify a local, hash-pinned train/validation/test manifest.

Only explicitly supplied local UTF-8 files are accepted. The manifest records
whole files as indivisible documents. This module does not fetch sources or
train a model. Exact duplicates are detected after case-folding and whitespace
normalization; it does not detect paraphrases or partial-document leakage.
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "manifest.json"
MANIFEST_VERSION = 1
SPLIT_NAMES = ("train", "validation", "test")
READ_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ManifestFiles:
    path: Path
    train: tuple[Path, ...]
    validation: tuple[Path, ...]
    test: tuple[Path, ...]
    seed: int | None


def _normalized_hash(path: Path) -> tuple[str, str, int]:
    """Return raw SHA-256, normalized-text SHA-256, and byte size in one pass."""
    raw_digest = hashlib.sha256()
    normalized_digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    byte_count = 0
    emitted = False
    pending_space = False

    def consume(text: str) -> None:
        nonlocal emitted, pending_space
        for char in text:
            for folded in char.casefold():
                if folded.isspace():
                    pending_space = True
                    continue
                if pending_space and emitted:
                    normalized_digest.update(b" ")
                pending_space = False
                normalized_digest.update(folded.encode("utf-8"))
                emitted = True

    with path.open("rb") as handle:
        while True:
            block = handle.read(READ_BYTES)
            if not block:
                break
            raw_digest.update(block)
            byte_count += len(block)
            consume(decoder.decode(block, final=False))
        consume(decoder.decode(b"", final=True))

    if not emitted:
        raise ValueError(f"source file is empty or whitespace-only: {path}")
    return raw_digest.hexdigest(), normalized_digest.hexdigest(), byte_count


def _resolve_source(value: str | Path) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"source is not a regular file: {path}")
    return path


def _stored_path(path: Path, manifest_dir: Path) -> str:
    try:
        return path.relative_to(manifest_dir).as_posix()
    except ValueError:
        return str(path)


def build_manifest(
    train_files: Sequence[str | Path],
    validation_files: Sequence[str | Path],
    test_files: Sequence[str | Path],
    output_path: str | Path = DEFAULT_MANIFEST,
    seed: int | None = None,
    license_id: str | None = None,
    provenance: str | None = None,
) -> Path:
    """Validate explicit split assignments and atomically save a pinned manifest.

    ``seed`` is provenance for an upstream assignment; this function does not
    reshuffle explicitly assigned files.
    """
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise TypeError("seed must be an integer")
    if not isinstance(license_id, str) or not license_id.strip():
        raise ValueError("a non-empty dataset license identifier is required")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("a non-empty dataset provenance description is required")
    supplied = {
        "train": train_files,
        "validation": validation_files,
        "test": test_files,
    }
    if any(not paths for paths in supplied.values()):
        raise ValueError("train, validation, and test must each contain at least one file")

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    seen_paths: dict[str, str] = {}
    seen_content: dict[str, str] = {}
    split_records: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
    split_bytes = {name: 0 for name in SPLIT_NAMES}

    for split_name in SPLIT_NAMES:
        for supplied_path in supplied[split_name]:
            path = _resolve_source(supplied_path)
            path_key = os.path.normcase(str(path))
            if path_key == os.path.normcase(str(output)):
                raise ValueError("manifest output path must not overwrite a corpus source")
            if path_key in seen_paths:
                raise ValueError(
                    f"source file appears more than once ({seen_paths[path_key]} and {split_name}): {path}"
                )
            raw_hash, content_hash, byte_size = _normalized_hash(path)
            previous_split = seen_content.get(content_hash)
            if previous_split is not None:
                raise ValueError(
                    f"duplicate normalized document occurs in {previous_split} and {split_name}: {path}"
                )
            seen_paths[path_key] = split_name
            seen_content[content_hash] = split_name
            split_bytes[split_name] += byte_size
            split_records[split_name].append({
                "path": _stored_path(path, output.parent),
                "sha256": raw_hash,
                "normalized_sha256": content_hash,
                "size_bytes": byte_size,
                "license": license_id.strip(),
                "provenance": provenance.strip(),
            })

    manifest = {
        "format": "kain_dataset_manifest",
        "version": MANIFEST_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "unit_of_split": "whole_file",
        "split_method": "explicit_file_assignment",
        "normalization_for_duplicate_check": "Unicode casefold + collapse whitespace",
        "splits": split_records,
        "counts": {
            name: {"files": len(split_records[name]), "bytes": split_bytes[name]}
            for name in SPLIT_NAMES
        },
        "test_policy": "Training may read test metadata for integrity checks but must never train or tune on test contents.",
    }

    fd, temporary = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return output


def load_manifest(manifest_path: str | Path = DEFAULT_MANIFEST) -> ManifestFiles:
    """Load and verify every manifest source; fail closed on drift or leakage."""
    manifest = Path(manifest_path).expanduser().resolve()
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read dataset manifest {manifest}: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != "kain_dataset_manifest":
        raise ValueError("invalid dataset manifest format")
    if data.get("version") != MANIFEST_VERSION:
        raise ValueError(f"unsupported dataset manifest version: {data.get('version')!r}")
    splits = data.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("manifest is missing its splits object")

    resolved: dict[str, tuple[Path, ...]] = {}
    seen_paths: dict[str, str] = {}
    seen_content: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        records = splits.get(split_name)
        if not isinstance(records, list) or not records:
            raise ValueError(f"manifest split {split_name!r} must contain at least one file")
        paths: list[Path] = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"manifest has an invalid file record in {split_name}")
            stored = record.get("path")
            if not isinstance(stored, str) or not stored:
                raise ValueError(f"manifest has an invalid path in {split_name}")
            raw_path = Path(stored)
            path = (raw_path if raw_path.is_absolute() else manifest.parent / raw_path).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"manifest source is missing: {path}")
            if not isinstance(record.get("license"), str) or not record["license"].strip():
                raise ValueError(f"manifest source is missing license metadata: {path}")
            if not isinstance(record.get("provenance"), str) or not record["provenance"].strip():
                raise ValueError(f"manifest source is missing provenance metadata: {path}")
            path_key = os.path.normcase(str(path))
            if path_key in seen_paths:
                raise ValueError(
                    f"manifest source appears more than once ({seen_paths[path_key]} and {split_name}): {path}"
                )
            raw_hash, content_hash, byte_size = _normalized_hash(path)
            if (raw_hash != record.get("sha256")
                    or content_hash != record.get("normalized_sha256")
                    or byte_size != record.get("size_bytes")):
                raise ValueError(f"manifest source changed since it was recorded: {path}")
            if content_hash in seen_content:
                raise ValueError(
                    f"duplicate normalized documents occur in {seen_content[content_hash]} and {split_name}: {path}"
                )
            seen_paths[path_key] = split_name
            seen_content[content_hash] = split_name
            paths.append(path)
        resolved[split_name] = tuple(paths)

    seed = data.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("manifest seed must be an integer or null")
    return ManifestFiles(
        path=manifest,
        train=resolved["train"],
        validation=resolved["validation"],
        test=resolved["test"],
        seed=seed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or verify KAIN's local dataset manifest.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="hash and save explicit train/validation/test files")
    build.add_argument("--train", nargs="+", required=True, help="training text files")
    build.add_argument("--validation", nargs="+", required=True, help="validation text files")
    build.add_argument("--test", nargs="+", required=True, help="sealed test text files")
    build.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    build.add_argument("--seed", type=int, default=None,
                       help="optional provenance seed used by an upstream split (does not reshuffle files)")
    build.add_argument("--license", dest="license_id", required=True,
                       help="license identifier covering every file in these splits")
    build.add_argument("--provenance", required=True,
                       help="where the files came from and how they were created")
    verify = subparsers.add_parser("verify", help="verify paths, hashes, and split separation")
    verify.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    try:
        if args.command == "build":
            path = build_manifest(args.train, args.validation, args.test, args.output, args.seed,
                                  args.license_id, args.provenance)
            print(f"Manifest saved: {path}")
        else:
            loaded = load_manifest(args.manifest)
            print(f"Manifest verified: {loaded.path}")
            for name in SPLIT_NAMES:
                print(f"{name}: {len(getattr(loaded, name))} file(s)")
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        parser.exit(2, f"Manifest error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
