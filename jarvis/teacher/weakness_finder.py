"""Find weak topics and classify wrong answers for remedial lessons."""

ERROR_TYPES = ("wrong_fact", "bad_math_step", "wrong_tool_call", "ignored_instruction", "repetition")


def find_weak_topics(scores: dict[str, float], threshold: float = 80.0) -> list[str]:
    return [topic for topic, score in scores.items() if score < threshold]


def group_errors(items: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups = {kind: [] for kind in ERROR_TYPES}
    for item in items:
        kind = item.get("error_type", "wrong_fact")
        groups[kind if kind in groups else "wrong_fact"].append(item)
    return groups

