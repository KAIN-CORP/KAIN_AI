"""Test a driver draft with mock connectors only."""

import json
from pathlib import Path

from device_registry.driver import DeviceDriver
from safety.permissions import SafetyGate


def dry_run(path: Path) -> dict:
    profile = json.loads(path.read_text(encoding="utf-8"))
    gate = SafetyGate(path.parents[2], lambda: False)
    driver = DeviceDriver(profile, gate, mock=True)
    action_name, action_spec = next(iter(profile["actions"].items()))
    arguments = {name: (bounds[0] + bounds[1]) / 2 for name, bounds in action_spec.get("parameters", {}).items()}
    try:
        result = driver.execute(action_name, **arguments)
    except PermissionError as exc:
        result = {"status": "denied as expected", "reason": str(exc)}
    return result

