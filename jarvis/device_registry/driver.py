"""Validated driver execution backed by a shared safety gate."""

from __future__ import annotations

from typing import Any

from connectors.bluetooth import BluetoothConnector
from connectors.can_bus import CanBusConnector
from connectors.gpio import GpioConnector
from connectors.mqtt import MqttConnector
from connectors.screen_control import ScreenControlConnector
from connectors.usb_serial import UsbSerialConnector
from connectors.wifi_http import WifiHttpConnector
from safety.permissions import SafetyGate, SafetyDenied


CONNECTORS = {"wifi_http": WifiHttpConnector, "bluetooth": BluetoothConnector,
              "usb_serial": UsbSerialConnector, "gpio": GpioConnector,
              "mqtt": MqttConnector, "can_bus": CanBusConnector,
              "screen_control": ScreenControlConnector}


class DeviceDriver:
    def __init__(self, profile: dict[str, Any], gate: SafetyGate, mock: bool = True,
                 confirm=None) -> None:
        self.profile, self.gate = profile, gate
        if profile.get("active", True) is False:
            raise SafetyDenied("This generated driver is inactive until a human approves it.")
        connector_type = CONNECTORS.get(profile.get("connector"))
        if connector_type is None:
            raise ValueError("Driver references an unsupported connector.")
        if confirm is not None:
            self.gate.confirm = confirm
        self.connector = connector_type(gate, mock=mock)
        self.connector.connect()

    def execute(self, action: str, *, human_approved: bool = False,
                physical_presence: bool = False, **parameters: Any) -> dict[str, Any]:
        spec = self.profile.get("actions", {}).get(action)
        if spec is None:
            raise SafetyDenied("This action is not declared in the device driver.")
        ranges = spec.get("parameters", {})
        if set(parameters) != set(ranges):
            raise ValueError("The action parameters do not match the declared driver.")
        for name, limits in ranges.items():
            value = parameters[name]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be a number.")
            self.gate.check_range(name, float(value), float(limits[0]), float(limits[1]))
        return self.connector.send(
            self.profile["device"], action, parameters,
            permission_level=self.profile.get("permission_level"),
            category=self.profile.get("category", "unknown"),
            approval_token=human_approved,
            physical_presence=physical_presence,
            dry_run=self.connector.mock,
            rate_limit_per_minute=self.profile.get("limits", {}).get("rate_per_minute"),
        )

    def disconnect(self) -> None:
        self.connector.disconnect()

