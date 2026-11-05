"""Load only declared device profiles in JSON-compatible YAML format."""

import json
from pathlib import Path


class DeviceRegistry:
    def __init__(self, drivers_dir: Path) -> None:
        self.drivers_dir = drivers_dir

    def list_devices(self) -> list[dict]:
        result = []
        for path in sorted(self.drivers_dir.glob("*.yaml")):
            try:
                profile = json.loads(path.read_text(encoding="utf-8"))
                if profile.get("active", True) is not False:
                    result.append(profile)
            except (OSError, json.JSONDecodeError):
                continue
        return result

    def get(self, name: str) -> dict | None:
        return next((item for item in self.list_devices() if item.get("device") == name), None)

