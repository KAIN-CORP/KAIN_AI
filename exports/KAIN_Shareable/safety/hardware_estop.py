"""Simulation-only emergency stop. It never talks to physical hardware."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock


@dataclass
class MockEmergencyStop:
    """Fail-closed stop latch for software simulations (not a real E-stop)."""

    stopped: bool = True

    def __post_init__(self) -> None:
        self._lock = Lock()

    def trigger(self) -> None:
        """Latch stop immediately; simulation only."""
        with self._lock:
            self.stopped = True

    def reset(self, *, operator_present: bool = False, confirmed: bool = False) -> None:
        """Clear the simulated latch only after explicit operator confirmation."""
        if not operator_present or not confirmed:
            raise PermissionError("MOCK stop reset requires operator presence and explicit confirmation")
        with self._lock:
            self.stopped = False

    def require_motion_permitted(self) -> None:
        """Raise unless the simulation's stop is explicitly cleared."""
        with self._lock:
            if self.stopped:
                raise PermissionError("MOCK emergency stop is active; motion denied")
