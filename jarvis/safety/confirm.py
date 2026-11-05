"""Human confirmation helpers. Non-interactive use fails closed."""

from __future__ import annotations


def ask_confirmation(message: str, input_fn=input) -> bool:
    """Ask a person to confirm; only an explicit Y/YES is accepted."""
    try:
        answer = input_fn(f"{message} Type YES to continue: ").strip().upper()
    except (EOFError, OSError):
        return False
    return answer in {"Y", "YES"}

