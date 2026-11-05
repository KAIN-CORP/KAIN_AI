"""Write next-round correction lessons from grouped wrong answers."""

from __future__ import annotations

from pathlib import Path

from teacher.weakness_finder import group_errors


def write_corrections(client, wrong_answers: list[dict[str, str]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for error_type, examples in group_errors(wrong_answers).items():
        if not examples:
            continue
        sample = examples[:5]
        prompt = (
            f"Teach a correction lesson for these {error_type} mistakes. For each include the wrong answer, "
            "why it is wrong, the correct answer, and exactly five similar practice questions with answers. "
            f"Examples: {sample}"
        )
        path = output_dir / f"correction_{error_type}.txt"
        path.write_text(client.complete(prompt), encoding="utf-8")
        results.append(path)
    return results
