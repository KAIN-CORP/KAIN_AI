"""
Phase 5: KAIN Hands Controller
==============================
Unifies KAIN's Hands (Browser, Terminal, Code Workspace, File Control,
Device/Driver Info) under a strict allowlist + SafetyGuard confirmation gate.
Extends workspaces.py, system_commands.py, and desktop_actions.py.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from safety_guard import PermissionLevel, SafetyGuard
from workspaces import BrowserPanel, CodeWorkspace, TerminalPanel

ROOT = Path(__file__).resolve().parent

STRICT_TERMINAL_ALLOWLIST = {
    "dir", "ls", "pwd", "echo", "python", "pytest", "git", "pip", "whoami", "hostname", "systeminfo"
}
RISKY_ACTIONS = {"write_file", "delete_file", "run_terminal_risky", "device_power"}


class HandsController:
    """Strict, safety-gated controller for Browser, Terminal, Workspace, Files, and Device Drivers."""

    def __init__(self, safety: Optional[SafetyGuard] = None) -> None:
        self.safety = safety or SafetyGuard()
        self.browser = BrowserPanel()
        self.terminal = TerminalPanel()
        self.code = CodeWorkspace()

    def _safe_path(self, rel_path: str) -> Path:
        target = (ROOT / rel_path).resolve()
        if ROOT.resolve() not in target.parents and target != ROOT.resolve():
            raise ValueError(f"Path outside workspace is blocked: {rel_path}")
        return target

    def list_files(self, rel_dir: str = ".") -> Dict[str, Any]:
        gate = self.safety.check_allowed("list_files", PermissionLevel.READ_ONLY, details={"dir": rel_dir})
        if not gate["allowed"]:
            return {"ok": False, **gate}
        target = self._safe_path(rel_dir)
        entries = sorted([p.name for p in target.iterdir()])[:100]
        return {"ok": True, "dir": str(target), "entries": entries}

    def read_file(self, rel_path: str) -> Dict[str, Any]:
        gate = self.safety.check_allowed("read_file", PermissionLevel.READ_ONLY, details={"path": rel_path})
        if not gate["allowed"]:
            return {"ok": False, **gate}
        target = self._safe_path(rel_path)
        if not target.exists():
            return {"ok": False, "error": f"File not found: {rel_path}"}
        return {"ok": True, "path": str(target), "content": target.read_text(encoding="utf-8", errors="replace")[:8000]}

    def write_workspace_file(self, rel_path: str, content: str, confirmed: bool = False) -> Dict[str, Any]:
        gate = self.safety.check_allowed(
            "write_file", PermissionLevel.STANDARD, risky=True, confirmed=confirmed, details={"path": rel_path}
        )
        if not gate["allowed"]:
            return {"ok": False, **gate}
        target = self._safe_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "path": str(target), "bytes": len(content.encode("utf-8"))}

    def run_terminal(self, command: str, confirmed: bool = False) -> Dict[str, Any]:
        parts = command.strip().split()
        if not parts:
            return {"ok": False, "error": "Empty command"}
        cmd_base = Path(parts[0]).name.lower().removesuffix(".exe")
        if cmd_base not in STRICT_TERMINAL_ALLOWLIST:
            gate = self.safety.check_allowed(
                "run_terminal_blocked", PermissionLevel.ADMIN, risky=True, confirmed=False, details={"cmd": command}
            )
            return {"ok": False, "reason": f"Command '{cmd_base}' is not in STRICT_TERMINAL_ALLOWLIST.", **gate}

        is_risky = any(tok in command.lower() for tok in ("rm ", "del ", "remove", "reset", "install", "uninstall", "push"))
        gate = self.safety.check_allowed(
            "run_terminal", PermissionLevel.STANDARD, risky=is_risky, confirmed=confirmed, details={"cmd": command}
        )
        if not gate["allowed"]:
            return {"ok": False, **gate}
        return self.terminal.run(command)

    def browse_url(self, url: str) -> Dict[str, Any]:
        gate = self.safety.check_allowed("browse_url", PermissionLevel.STANDARD, details={"url": url})
        if not gate["allowed"]:
            return {"ok": False, **gate}
        return self.browser.open_url(url)

    def device_and_driver_info(self) -> Dict[str, Any]:
        gate = self.safety.check_allowed("device_driver_info", PermissionLevel.READ_ONLY)
        if not gate["allowed"]:
            return {"ok": False, **gate}
        disk = shutil.disk_usage(str(ROOT))
        drivers: List[str] = []
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_PnPSignedDriver | Select-Object -First 8 -ExpandProperty DeviceName"],
                capture_output=True, text=True, timeout=6,
            )
            if proc.returncode == 0:
                drivers = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        except Exception:
            pass
        return {
            "ok": True,
            "os": platform.platform(),
            "processor": platform.processor(),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "sample_drivers": drivers,
        }
