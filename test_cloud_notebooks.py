"""Static safety and syntax checks for the free cloud training notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import re


def test_cloud_notebooks_parse_and_have_a_single_repo_url_setup() -> None:
    root = Path(__file__).parent
    for name in ("colab_train.ipynb", "kaggle_train.ipynb"):
        payload = json.loads((root / "cloud" / name).read_text(encoding="utf-8"))
        cells = payload["cells"]
        code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
        assert code_cells
        config = "".join(code_cells[0]["source"])
        assert 'REPO_URL = ""' in config
        assert "raise ValueError" in config
        for cell in code_cells:
            compile("".join(cell["source"]), name, "exec")
        source = "\n".join("".join(cell.get("source", [])) for cell in cells)
        placeholders = re.findall(r"(?:PASTE_[A-Z0-9_]+|YOUR_REPO|YOUR-REPO|TODO)", source, re.I)
        assert not placeholders
