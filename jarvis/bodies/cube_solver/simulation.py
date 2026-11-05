"""Sticker-level 3D cube simulation with a Kociemba solver when installed."""

from __future__ import annotations

from bodies.cube_solver.solver import SOLVED_STATE, solve_facelets

FACE_NORMALS = {"U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1),
                "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1)}


def _face_positions(face: str) -> list[tuple[int, int, int]]:
    if face == "U": return [(x, 1, z) for z in (-1, 0, 1) for x in (-1, 0, 1)]
    if face == "R": return [(1, y, z) for y in (1, 0, -1) for z in (1, 0, -1)]
    if face == "F": return [(x, y, 1) for y in (1, 0, -1) for x in (-1, 0, 1)]
    if face == "D": return [(x, -1, z) for z in (1, 0, -1) for x in (-1, 0, 1)]
    if face == "L": return [(-1, y, z) for y in (1, 0, -1) for z in (-1, 0, 1)]
    return [(x, y, -1) for y in (1, 0, -1) for x in (1, 0, -1)]


def _cross(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _clockwise(vector: tuple[int, int, int], axis: tuple[int, int, int]) -> tuple[int, int, int]:
    # 90 degree rotation by -90 degrees around the outward face normal.
    cross = _cross(axis, vector)
    dot = sum(a * b for a, b in zip(axis, vector))
    return tuple(-cross[i] + axis[i] * dot for i in range(3))


def _solved_stickers() -> dict[tuple[tuple[int, int, int], tuple[int, int, int]], str]:
    stickers = {}
    for face, normal in FACE_NORMALS.items():
        for position in _face_positions(face):
            stickers[(position, normal)] = face
    return stickers


def _facelets(stickers: dict) -> str:
    return "".join(stickers[(position, FACE_NORMALS[face])] for face in "URFDLB" for position in _face_positions(face))


class CubeSimulation:
    def __init__(self, facelets: str = SOLVED_STATE) -> None:
        if len(facelets) != 54:
            raise ValueError("A cube state must contain exactly 54 facelets.")
        self.stickers = _solved_stickers()
        if facelets != SOLVED_STATE:
            # Load a standard URFDLB facelet state into sticker coordinates.
            index = 0
            for face in "URFDLB":
                normal = FACE_NORMALS[face]
                for position in _face_positions(face):
                    self.stickers[(position, normal)] = facelets[index]
                    index += 1
        self.history: list[str] = []

    @property
    def facelets(self) -> str:
        return _facelets(self.stickers)

    def apply(self, move: str) -> None:
        face = move[:1].upper()
        if face not in FACE_NORMALS or move[1:] not in {"", "'", "2"}:
            raise ValueError(f"Invalid cube move: {move}")
        turns = 2 if move.endswith("2") else (3 if move.endswith("'") else 1)
        axis = FACE_NORMALS[face]
        for _ in range(turns):
            moved = {}
            for (position, normal), color in self.stickers.items():
                if sum(p * a for p, a in zip(position, axis)) == 1:
                    position = _clockwise(position, axis)
                    normal = _clockwise(normal, axis)
                moved[(position, normal)] = color
            self.stickers = moved
        self.history.append(move)

    def apply_moves(self, moves: list[str]) -> None:
        for move in moves:
            self.apply(move)

    def solve(self) -> list[str]:
        if self.facelets == SOLVED_STATE:
            return []
        try:
            answer = solve_facelets(self.facelets)
            return answer.split()
        except RuntimeError:
            # In simulation, known moves can always be reversed without a solver library.
            if not self.history:
                raise
            return [move[:-1] if move.endswith("'") else move + "'" if not move.endswith("2") else move
                    for move in reversed(self.history)]
