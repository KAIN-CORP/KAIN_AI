"""Simple bounded-rate controller; every operation checks stop and limits."""

import time

from safety.permissions import ActionRequest, SafetyDenied, SafetyGate


class Controller:
    def __init__(self, kill_switch, gate: SafetyGate, max_hz: int = 100,
                 max_speed_mps: float = 0.25,
                 workspace: dict[str, tuple[float, float]] | None = None) -> None:
        self.kill_switch = kill_switch
        self.gate = gate
        self.interval = 1.0 / min(max(int(max_hz), 1), 1000)
        if gate.max_actions_per_minute < min(max(int(max_hz), 1), 1000) * 60:
            raise ValueError("Set the safety gate rate limit high enough for the selected controller frequency.")
        self.max_speed_mps = max_speed_mps
        self.workspace = workspace or {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 1.0)}

    def run(self, target, apply, duration_seconds: float = 0.1) -> int:
        if duration_seconds <= 0 or duration_seconds > 10:
            raise ValueError("Duration must be in (0, 10] seconds.")
        deadline, count = time.monotonic() + duration_seconds, 0
        while time.monotonic() < deadline:
            if self.kill_switch.is_active():
                self.gate.authorize(ActionRequest("controller", "stop", permission_level=1))
                apply({"action": "stop"})
                raise SafetyDenied("Emergency stop requested; controller halted.")
            speed = float(target.get("speed_mps", 0.0))
            SafetyGate.check_range("speed_mps", speed, 0.0, self.max_speed_mps)
            for axis, bounds in self.workspace.items():
                if axis in target:
                    SafetyGate.check_range(axis, float(target[axis]), *bounds)
            self.gate.authorize(ActionRequest("controller", "move", permission_level=1))
            apply(target)
            count += 1
            time.sleep(min(self.interval, max(0, deadline - time.monotonic())))
        return count

