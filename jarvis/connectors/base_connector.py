"""Base connector whose sends require authorization and default to dry-run."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from safety.permissions import ActionRequest, SafetyGate


class BaseConnector(ABC):
    name = "base"

    def __init__(self, gate: SafetyGate, mock: bool = True) -> None:
        self.gate, self.mock = gate, mock
        self.connected = False
        self.last_message: dict[str, Any] | None = None

    def connect(self, **_settings: Any) -> bool:
        self.connected = True
        return True

    def send(self, device: str, action: str, parameters: dict[str, Any], permission_level: int = 3,
             category: str = "ordinary", physical_presence: bool = False,
             approval_token: bool = False, dry_run: bool = True,
             rate_limit_per_minute: int | None = None) -> dict[str, Any]:
        self.gate.authorize(ActionRequest(device, action, permission_level, category,
                                          physical_presence, approval_token, rate_limit_per_minute))
        if not self.connected:
            raise ConnectionError("Connect before sending a device action.")
        if self.mock or dry_run:
            result = {"status": "dry_run", "connector": self.name, "device": device,
                      "action": action, "parameters": parameters}
        else:
            result = self._send_real(device, action, parameters)
        self.last_message = result
        return result

    @abstractmethod
    def _send_real(self, device: str, action: str, parameters: dict[str, Any]) -> dict[str, Any]:
        """Implement only after connection-specific constraints are defined."""
        raise NotImplementedError

    def read(self, device: str) -> dict[str, Any]:
        if not self.connected:
            raise ConnectionError("Connect before reading a device.")
        return {"device": device, "status": "mock", "last_message": self.last_message}

    def disconnect(self) -> None:
        self.connected = False

