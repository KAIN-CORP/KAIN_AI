"""Create disk-backed byte-token memmaps from a verified split manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from dataset_manifest import DEFAULT_MANIFEST, load_manifest
from tokenizer import BOS_ID, EOS_ID, BYTE_OFFSET


FORMAT = "kain_byte_token_memmap_v1"
READ_BYTES = 1024 * 1024


def manifest_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _encode_split(paths: tuple[Path, ...], output: Path) -> tuple[int, list[list[int]]]:
    count = sum(path.stat().st_size + 2 for path in paths)
    if count < 1:
        raise ValueError("split has no tokens")
    output.parent.mkdir(parents=True, exist_ok=True)
    mapped = np.memmap(output, dtype=np.uint16, mode="w+", shape=(count,))
    offset = 0
    document_offsets: list[list[int]] = []
    for path in paths:
        document_start = offset
        mapped[offset] = BOS_ID
        offset += 1
        with path.open("rb") as stream:
            while True:
                block = stream.read(READ_BYTES)
                if not block:
                    break
                token_ids = np.frombuffer(block, dtype=np.uint8).astype(np.uint16) + BYTE_OFFSET
                mapped[offset:offset + len(token_ids)] = token_ids
                offset += len(token_ids)
        mapped[offset] = EOS_ID
        offset += 1
        document_offsets.append([document_start, offset])
    mapped.flush()
    del mapped
    if offset != count:
        raise AssertionError(f"encoded {offset} tokens, expected {count}")
    return count, document_offsets


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(READ_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def build_memmaps(manifest_path: Path = DEFAULT_MANIFEST,
                  output_dir: Path = Path("data/token_memmap")) -> Path:
    """Stream each manifest split into a ``uint16`` NumPy memory map."""
    manifest_path = manifest_path.expanduser().resolve()
    manifest = load_manifest(manifest_path)
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_count, train_offsets = _encode_split(manifest.train, output_dir / "train.bin")
    validation_count, validation_offsets = _encode_split(manifest.validation, output_dir / "val.bin")
    counts = {
        "train": train_count, "validation": validation_count,
    }
    # Keep the sealed test split out of training artifacts; its manifest hashes
    # remain the audit record and its contents are never encoded here.
    metadata: dict[str, Any] = {
        "format": FORMAT,
        "manifest": str(manifest.path),
        "manifest_sha256": manifest_digest(manifest.path),
        "tokenizer": {"kind": "byte", "vocab_size": BYTE_OFFSET + 256,
                      "pad_id": 0, "bos_id": BOS_ID, "eos_id": EOS_ID},
        "dtype": "uint16",
        "counts": counts,
        "files": {"train": "train.bin", "validation": "val.bin"},
        "document_offsets": {"train": train_offsets, "validation": validation_offsets},
        "file_sha256": {"train": _file_sha256(output_dir / "train.bin"),
                        "validation": _file_sha256(output_dir / "val.bin")},
        "license_provenance": {
            split: [{"path": str(path), "license": record["license"],
                     "provenance": record["provenance"]}
                    for path, record in zip(getattr(manifest, split),
                                            json.loads(manifest.path.read_text(encoding="utf-8"))["splits"][split])]
            for split in ("train", "validation")
        },
        "test_policy": "sealed test files are not converted or used by this training pipeline",
    }
    temporary = output_dir / "metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(temporary, output_dir / "metadata.json")
    return output_dir


def load_memmaps(output_dir: Path, manifest_path: Path) -> tuple[np.memmap, np.memmap, dict[str, Any]]:
    """Fail closed if the memmap no longer matches its source manifest."""
    output_dir = output_dir.expanduser().resolve()
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    manifest_path = manifest_path.expanduser().resolve()
    if metadata.get("format") != FORMAT or metadata.get("dtype") != "uint16":
        raise ValueError("unsupported token memmap format")
    if metadata.get("manifest_sha256") != manifest_digest(manifest_path):
        raise ValueError("token memmap was built from a different or changed manifest")
    maps = []
    for split in ("train", "validation"):
        path = output_dir / metadata["files"][split]
        count = int(metadata["counts"][split])
        if count < 1 or path.stat().st_size != count * np.dtype(np.uint16).itemsize:
            raise ValueError(f"invalid token memmap size for {split}")
        if metadata.get("file_sha256", {}).get(split) != _file_sha256(path):
            raise ValueError(f"token memmap content hash mismatch for {split}")
        mapped = np.memmap(path, dtype=np.uint16, mode="r", shape=(count,))
        offsets = metadata.get("document_offsets", {}).get(split)
        if not isinstance(offsets, list) or not offsets:
            raise ValueError(f"missing document offsets for {split}")
        previous_end = 0
        for bounds in offsets:
            if (not isinstance(bounds, list) or len(bounds) != 2
                    or not all(isinstance(value, int) for value in bounds)):
                raise ValueError(f"invalid document offsets for {split}")
            start, end = bounds
            if (start != previous_end or end <= start or end > count
                    or int(mapped[start]) != BOS_ID or int(mapped[end - 1]) != EOS_ID):
                raise ValueError(f"document boundaries are invalid for {split}")
            previous_end = end
        if previous_end != count:
            raise ValueError(f"document offsets do not cover {split}")
        maps.append(mapped)
    return maps[0], maps[1], metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=Path("data/token_memmap"))
    args = parser.parse_args()
    output = build_memmaps(args.manifest, args.output_dir)
    print(f"Created token memmaps in {output}: train.bin, val.bin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
