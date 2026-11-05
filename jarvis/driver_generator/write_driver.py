"""Create an inactive, conservative JSON-compatible YAML driver draft."""

import json
from pathlib import Path
import re


def write_driver(device: str, connector: str, actions: dict, output_dir: Path) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", device):
        raise ValueError("Device names must be lowercase letters, digits, and underscores.")
    if connector not in {"wifi_http", "bluetooth", "usb_serial", "gpio", "mqtt", "can_bus", "screen_control"}:
        raise ValueError("Choose a supported connector name.")
    if not isinstance(actions, dict) or not actions or len(actions) > 20:
        raise ValueError("Provide between 1 and 20 actions.")
    for name, spec in actions.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", name) or not isinstance(spec, dict):
            raise ValueError("Each action needs a safe name and parameter ranges.")
        for bounds in spec.get("parameters", {}).values():
            if not isinstance(bounds, list) or len(bounds) != 2 or not all(isinstance(x, (int, float)) for x in bounds) or bounds[0] > bounds[1]:
                raise ValueError("Each parameter needs numeric minimum and maximum values.")
    profile = {"device": device, "connector": connector, "permission_level": 3,
               "category": "unknown", "actions": actions, "limits": {"rate_per_minute": 1},
               "active": False}
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{device}.yaml"
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return path

