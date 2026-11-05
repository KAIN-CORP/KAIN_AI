"""Central authorization gate. Device code must call this before acting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from threading import Lock
from typing import Callable


class SafetyDenied(PermissionError):
    """Raised when an action is not permitted by the safety policy."""


@dataclass(frozen=True)
class ActionRequest:
    device: str
    action: str
    permission_level: int | None = None
    category: str = "ordinary"
    physical_presence: bool = False
    approval_token: bool = False
    rate_limit_per_minute: int | None = None


class SafetyGate:
    """Fail-closed authorization, path containment, and numeric limit checks."""

    HIGH_RISK_CATEGORIES = {"unknown", "car", "medical", "power_system"}

    def __init__(
        self,
        workspace: Path,
        kill_switch: Callable[[], bool],
        confirm: Callable[[str], bool] | None = None,
        audit: Callable[..., None] | None = None,
        max_actions_per_minute: int = 30,
        hardware_estop: Callable[[], bool] | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.kill_switch = kill_switch
        self.confirm = confirm or (lambda _message: False)
        if audit is None:
            from safety.audit_log import AuditLog
            self.audit = AuditLog(self.workspace / "reports" / "audit.jsonl").write
        else:
            self.audit = audit
        self.hardware_estop = hardware_estop
        self.max_actions_per_minute = max(1, int(max_actions_per_minute))
        self._action_times: dict[str, list[float]] = {}
        self._rate_lock = Lock()

    def authorize(self, request: ActionRequest) -> bool:
        """Return True only after all checks pass; denial raises SafetyDenied."""
        try:
            is_stop = request.action.lower() in {"stop", "emergency_stop"}
            if is_stop:
                self.audit("authorized", device=request.device, action=request.action, level=request.permission_level)
                return True
            if self.kill_switch() and request.action.lower() not in {"stop", "emergency_stop"}:
                raise SafetyDenied("The stop switch is active.")
            if self.hardware_estop is not None and self.hardware_estop() and request.action.lower() not in {"stop", "emergency_stop"}:
                raise SafetyDenied("The hardware emergency stop is active or unavailable.")
            level = 3 if request.permission_level is None else request.permission_level
            if request.category in self.HIGH_RISK_CATEGORIES:
                level = 3
            if isinstance(level, bool) or not isinstance(level, int) or level not in (0, 1, 2, 3):
                raise SafetyDenied("Unknown permission level; defaulting to human approval.")
            if level == 0 and request.action.lower() not in {"read", "inspect", "status"}:
                raise SafetyDenied("This device is read-only.")
            if level == 2 and not self.confirm(f"Allow {request.action} on {request.device}?"):
                raise SafetyDenied("The action was not confirmed.")
            if level == 3 and not (request.approval_token and request.physical_presence):
                raise SafetyDenied("This action needs human approval and physical presence.")
            if level == 3 and not self.confirm(f"Level 3 action: allow {request.action} on {request.device} while physically present?"):
                raise SafetyDenied("The human did not confirm this high-risk action.")
            with self._rate_lock:
                now = time.monotonic()
                times = [t for t in self._action_times.get(request.device, []) if now - t < 60]
                if request.rate_limit_per_minute is not None and request.rate_limit_per_minute < 1:
                    raise SafetyDenied("The device rate limit is invalid.")
                limit = min(self.max_actions_per_minute,
                            request.rate_limit_per_minute if request.rate_limit_per_minute is not None else self.max_actions_per_minute)
                if len(times) >= limit:
                    self._action_times[request.device] = times
                    raise SafetyDenied("The action rate limit has been reached.")
                times.append(now)
                self._action_times[request.device] = times
            self.audit("authorized", device=request.device, action=request.action, level=level)
            return True
        except SafetyDenied as exc:
            self.audit("denied", device=request.device, action=request.action, reason=str(exc))
            raise

    def workspace_path(self, relative_path: str) -> Path:
        """Resolve a workspace file and reject traversal or symlink escapes."""
        candidate = (self.workspace / relative_path).resolve()
        if candidate != self.workspace and self.workspace not in candidate.parents:
            raise SafetyDenied("That file is outside the allowed workspace.")
        return candidate

    @staticmethod
    def check_range(name: str, value: float, minimum: float, maximum: float) -> None:
        """Reject non-finite or out-of-range numeric action arguments."""
        import math

        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
            raise SafetyDenied(f"{name} must be between {minimum} and {maximum}.")

