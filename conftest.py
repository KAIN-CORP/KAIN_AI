"""Supply the temporary folder expected by the legacy phase 7 script under pytest."""
from pathlib import Path
import pytest


@pytest.fixture
def tmp(tmp_path: Path) -> Path:
    return tmp_path
