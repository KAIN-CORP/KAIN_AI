"""Collect a small public TinyStories sample plus optional local resources."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


HF_ROWS = "https://datasets-server.huggingface.co/rows"


def _collect_hf_text(dataset: str, config: str, output: Path, rows: int,
                     preferred_fields: tuple[str, ...]) -> bool:
    params = urlencode({"dataset": dataset, "config": config, "split": "train", "offset": 0,
                        "length": min(max(rows, 1), 100)})
    with urlopen(f"{HF_ROWS}?{params}", timeout=30) as response:
        body = json.loads(response.read().decode("utf-8"))
    texts = []
    for item in body.get("rows", []):
        row = item.get("row", {})
        preferred = []
        for key in preferred_fields:
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                preferred.append(f"{key}: {value[:20000]}")
            elif isinstance(value, (list, dict)):
                preferred.append(f"{key}: {json.dumps(value, ensure_ascii=False)[:20000]}")
        value = "\n".join(preferred) if preferred else "\n".join(
            f"{key}: {val}" for key, val in row.items()
            if isinstance(val, str) and any(word in key.lower() for word in ("text", "question", "answer", "code", "solution", "content"))
        )
        if isinstance(value, str) and len(value.strip()) > 40:
            texts.append(value.strip())
    if not texts:
        return False
    output.write_text("\n\n".join(texts), encoding="utf-8")
    return True


def _collect_wikipedia(output: Path, rows: int) -> bool:
    """Fetch short extracts through the public Wikimedia API with attribution."""
    from urllib.parse import urlencode

    titles = ["Transformer (deep learning)", "Photosynthesis", "Electricity", "Python (programming language)",
              "Triangle", "Solar System", "Bread", "World Wide Web", "Robot", "Water"][:max(1, min(rows, 10))]
    params = urlencode({"action": "query", "format": "json", "prop": "extracts", "explaintext": 1,
                        "exchars": 4000, "titles": "|".join(titles)})
    request = Request(f"https://en.wikipedia.org/w/api.php?{params}", headers={"User-Agent": "KAIN_AI local learning prototype/1.0 (educational use)"})
    with urlopen(request, timeout=30) as response:
        body = json.loads(response.read().decode("utf-8"))
    extracts = [page.get("extract", "") for page in body.get("query", {}).get("pages", {}).values()]
    texts = [text for text in extracts if len(text.strip()) > 100]
    if not texts:
        return False
    output.write_text("\n\n".join(texts), encoding="utf-8")
    return True


def collect(output_dir: Path, rows: int = 100, allow_download: bool = True) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    project_root = output_dir.resolve().parents[1]
    resources = project_root / "resources"
    if resources.exists():
        for source in sorted(resources.rglob("*.txt")):
            target = output_dir / f"local_{source.name}"
            target.write_text(source.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
            outputs.append(target)
    if allow_download:
        sources = [
            ("tinystories_sample.txt", "roneneldan/TinyStories", "default", ("text",), "cdla-sharing-1.0", _collect_hf_text),
            ("fineweb_edu_sample.txt", "HuggingFaceFW/fineweb-edu", "sample-10BT", ("text",), "odc-by-1.0", _collect_hf_text),
            ("public_code_sample.txt", "codeparrot/apps", "default", ("question", "solutions", "input_output"), "mit", _collect_hf_text),
        ]
        records = []
        failures = []
        for filename, dataset, config, fields, license_name, collector in sources:
            target = output_dir / filename
            try:
                success = collector(dataset, config, target, min(rows, 50), fields)
                if success:
                    outputs.append(target)
                    records.append({"dataset": dataset, "config": config, "license": license_name,
                                    "synthetic_text": dataset == "roneneldan/TinyStories",
                                    "source": f"https://huggingface.co/datasets/{dataset}"})
            except Exception as exc:
                failures.append(f"{dataset}: {type(exc).__name__}")
        wiki_path = output_dir / "wikipedia_sample.txt"
        try:
            if _collect_wikipedia(wiki_path, max(1, rows // 10)):
                outputs.append(wiki_path)
                records.append({"dataset": "English Wikipedia extracts", "license": "cc-by-sa",
                                "source": "https://en.wikipedia.org/wiki/Special:ApiHelp/query+extracts"})
        except Exception as exc:
            failures.append(f"Wikipedia: {type(exc).__name__}")
        if records:
            (output_dir / "collection_sources.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        if failures:
            (output_dir / "collection_status.txt").write_text(
                "Some public sources were unavailable. Existing and local material can still be used.\n" + "\n".join(failures),
                encoding="utf-8",
            )
    return outputs

