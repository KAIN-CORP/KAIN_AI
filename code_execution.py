"""Fail-closed entry point for arbitrary generated code.

The project has a restricted AST exercise evaluator, but no OS sandbox for
general programs. Therefore arbitrary code execution is disabled, including
when callers pass an opt-in flag. This prevents accidental unsafe execution.
"""

from __future__ import annotations


class CodeExecutionDisabled(RuntimeError):
    """Raised whenever a caller requests arbitrary code execution."""


def run_untrusted_code(source: str, *, enabled: bool = False) -> str:
    """Refuse arbitrary code instead of running it in the main process."""
    del source  # Never inspect, log, spawn, or execute untrusted source here.
    if enabled:
        raise CodeExecutionDisabled(
            "arbitrary code execution has no supported OS sandbox and remains disabled"
        )
    raise CodeExecutionDisabled("arbitrary code execution is disabled")
