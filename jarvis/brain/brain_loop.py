"""Bounded perceive/plan/act/observe loop with kill-switch checks every step."""

from __future__ import annotations

import time
from typing import Callable

from brain.planner import plan
from safety.permissions import SafetyDenied


def run(goal: str, tools, kill_switch, max_steps: int = 10, timeout_seconds: float = 30,
        observe: Callable[[str], None] | None = None, learn: Callable[[list[str]], None] | None = None,
        planner: Callable[[str, int], list[dict]] | None = None) -> list[str]:
    if max_steps < 1 or max_steps > 100:
        raise ValueError("max_steps must be between 1 and 100")
    deadline = time.monotonic() + max(0.1, timeout_seconds)
    plan_steps = planner(goal, max_steps) if planner else plan(goal, max_steps)
    results: list[str] = []
    for item in plan_steps:
        if kill_switch.is_active():
            raise SafetyDenied("The stop switch is active; the brain loop stopped.")
        if time.monotonic() >= deadline:
            results.append("Stopped: time limit reached.")
            break
        response = f"Plan step ready: {item['step']}"
        if "tool" in item and isinstance(item.get("arguments"), dict):
            try:
                tool_result = tools.call(item["tool"], item["arguments"])
                response = f"Tool {item['tool']} returned: {tool_result}"
            except Exception as exc:
                response = f"Action stopped safely ({type(exc).__name__})."
        if observe:
            observe(response)
        results.append(response)
    if learn:
        learn(results)
    return results

