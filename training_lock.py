"""Cross-process lock for programs that train and save the same Brain checkpoint."""

from __future__ import annotations

import errno
import hashlib
import os
import tempfile
from pathlib import Path
from typing import BinaryIO


class CheckpointBusyError(RuntimeError):
    """Raised when another process already owns a checkpoint for training."""


class CheckpointLock:
    """Hold an OS file lock keyed by a resolved checkpoint path."""

    def __init__(self, checkpoint_path: str | os.PathLike[str]):
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        key = hashlib.sha256(os.path.normcase(str(checkpoint)).encode("utf-8")).hexdigest()
        lock_dir = Path(tempfile.gettempdir()) / "kain-checkpoint-locks"
        self.lock_path = lock_dir / f"{key}.lock"
        self.checkpoint_path = checkpoint
        self._file: BinaryIO | None = None

    def __enter__(self) -> "CheckpointLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.lock_path.open("a+b")
        try:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            busy = exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or getattr(
                exc, "winerror", None
            ) in (33, 36)
            if busy:
                raise CheckpointBusyError(
                    f"checkpoint is already in use: {self.checkpoint_path}. "
                    "Stop the other teacher before starting this one."
                ) from exc
            raise
        self._file = stream
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        stream, self._file = self._file, None
        if stream is None:
            return
        try:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()
