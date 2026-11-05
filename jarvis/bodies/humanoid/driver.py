"""Humanoid skeleton stays simulation-only and clamps joint values."""

from safety.permissions import SafetyGate


class HumanoidSkeleton:
    def __init__(self) -> None:
        self.stopped = False

    def execute(self, joint: str, degrees: float) -> dict:
        if self.stopped:
            return {"status": "stopped"}
        if joint not in {"left_arm", "right_arm", "left_leg", "right_leg"}:
            raise ValueError("Unknown simulated joint.")
        SafetyGate.check_range("degrees", degrees, -30, 30)
        return {"status": "simulated", "joint": joint, "degrees": degrees}

    def stop(self) -> None:
        self.stopped = True

