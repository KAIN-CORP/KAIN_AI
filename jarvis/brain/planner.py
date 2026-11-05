"""Conservative JSON plan parsing; device plans still pass the safety gate."""

import json


def plan(goal: str, max_steps: int = 10) -> list[dict[str, str]]:
    """Make a safe one-step ask/inspect plan when no planning model is available."""
    if not goal.strip():
        return []
    return [{"step": "clarify_or_inspect", "goal": goal.strip()[:500]}][:max_steps]


def parse_plan(raw: str, max_steps: int = 10) -> list[dict[str, object]]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list) or len(data) > max_steps:
        return []
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("step"), str)]

