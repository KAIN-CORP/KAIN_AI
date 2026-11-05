"""Software interface for a normally-open hardware emergency-stop signal."""

from typing import Callable


class HardwareEStop:
    def __init__(self, read_estop_active: Callable[[], bool] | None = None) -> None:
        # No physical input means mock mode: no hardware action is permitted.
        self._reader = read_estop_active

    @property
    def available(self) -> bool:
        return self._reader is not None

    def is_active(self) -> bool:
        if self._reader is None:
            return True
        try:
            return bool(self._reader())
        except Exception:
            return True

