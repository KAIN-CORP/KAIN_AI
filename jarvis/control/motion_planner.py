"""Clamp desired motion to declared workspace and speed limits."""

from safety.permissions import SafetyGate


def clamp_motion(position: dict[str, float], speed_mps: float,
                 workspace: dict[str, tuple[float, float]], max_speed_mps: float) -> dict[str, float]:
    SafetyGate.check_range("speed_mps", speed_mps, 0.0, max_speed_mps)
    result = {"speed_mps": speed_mps}
    for axis, bounds in workspace.items():
        if axis not in position:
            raise ValueError(f"Missing {axis} coordinate.")
        SafetyGate.check_range(axis, float(position[axis]), *bounds)
        result[axis] = float(position[axis])
    return result

