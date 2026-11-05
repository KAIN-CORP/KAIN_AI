"""Kociemba two-phase cube solver adapter with a solved-state mock fallback."""

SOLVED_STATE = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"


def solve_facelets(facelets: str) -> str:
    """Solve a standard 54-facelet cube string using the optional kociemba package."""
    if len(facelets) != 54:
        raise ValueError("A cube state must contain exactly 54 facelets.")
    if facelets == SOLVED_STATE:
        return ""
    try:
        import kociemba
    except ImportError as exc:
        raise RuntimeError("Install the optional kociemba package to solve a scrambled cube.") from exc
    return kociemba.solve(facelets)

