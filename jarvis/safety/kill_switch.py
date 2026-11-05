"""File-based emergency stop that defaults to stopped if it cannot be read."""

from pathlib import Path


class KillSwitch:
    def __init__(self, flag_path: Path) -> None:
        self.flag_path = flag_path

    def is_active(self) -> bool:
        try:
            return self.flag_path.exists() and self.flag_path.read_text(encoding="utf-8").strip().lower() != "off"
        except OSError:
            return True

    def stop(self) -> None:
        self.flag_path.parent.mkdir(parents=True, exist_ok=True)
        self.flag_path.write_text("STOP\n", encoding="utf-8")

    def reset(self) -> None:
        """Reset is an explicit human operation, never called by the model."""
        self.flag_path.parent.mkdir(parents=True, exist_ok=True)
        self.flag_path.write_text("off\n", encoding="utf-8")

