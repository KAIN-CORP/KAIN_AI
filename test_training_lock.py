"""Checks that separate teachers cannot train the same checkpoint at once."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from training_lock import CheckpointLock


class CheckpointLockTests(unittest.TestCase):
    def test_other_process_cannot_lock_checkpoint_until_owner_exits(self) -> None:
        code = """
import sys
from training_lock import CheckpointLock, CheckpointBusyError
try:
    with CheckpointLock(sys.argv[1]):
        pass
except CheckpointBusyError:
    raise SystemExit(17)
"""
        with tempfile.TemporaryDirectory(prefix="kain-lock-test-") as tmp:
            checkpoint = Path(tmp) / "brain.pt"
            with CheckpointLock(checkpoint):
                result = subprocess.run(
                    [sys.executable, "-c", code, str(checkpoint)],
                    cwd=Path(__file__).resolve().parent,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 17, result.stderr)

            # Process exit releases the OS lock; the persistent lock file is harmless.
            with CheckpointLock(checkpoint):
                pass


if __name__ == "__main__":
    unittest.main()
