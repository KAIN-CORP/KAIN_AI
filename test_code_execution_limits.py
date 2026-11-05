"""Tests that arbitrary code is denied before it can consume resources."""

from __future__ import annotations

import pytest

from code_execution import CodeExecutionDisabled, run_untrusted_code


@pytest.mark.parametrize(
    "source",
    [
        "while True: pass",
        "payload = 'x' * (10 ** 12)",
    ],
    ids=["infinite-loop", "memory-bomb"],
)
def test_arbitrary_code_is_disabled_by_default(source: str) -> None:
    with pytest.raises(CodeExecutionDisabled, match="disabled"):
        run_untrusted_code(source)


def test_opt_in_does_not_bypass_missing_sandbox() -> None:
    with pytest.raises(CodeExecutionDisabled, match="no supported OS sandbox"):
        run_untrusted_code("print('never run')", enabled=True)
