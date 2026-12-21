"""
Phase 10: KAIN Safety Guard (Kill Switch, Action Logs, Permission Levels)
=========================================================================
Extends safety/hardware_estop.py with:
1. Persistent Kill Switch (blocks all Hands/Self-Improvement actions when active).
2. Permission Levels: READ_ONLY < STANDARD < ADMIN.
3. Append-only Action Audit Log (KAIN_STATE/action_log.jsonl).
"""

from __future__ import annotations

import json
import time
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional

from safety.hardware_estop import MockEmergencyStop

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "KAIN_STATE"
STATE_DIR.mkdir(parents=True, exist_ok=True)
SAFETY_STATE_FILE = STATE_DIR / "safety_state.json"
ACTION_LOG_FILE = STATE_DIR / "action_log.jsonl"


class PermissionLevel(IntEnum):
    READ_ONLY = 1
    STANDARD = 2
    ADMIN = 3


AUTHORIZATION_REQUIRED_CATEGORIES = {
    "private_accounts": "Accessing private accounts",
    "send_communications": "Sending communications",
    "spend_money": "Spending money",
    "external_deployment": "External deployment",
    "destructive_fs": "Destructive filesystem operations",
    "privileged_install": "Installing privileged software",
    "security_policy": "Changing security policies",
    "sensitive_info": "Accessing sensitive information",
    "external_impact": "Actions affecting external systems or people",
}


class SafetyGuard:
    """Central safety gate for all KAIN Hands, File, Terminal, and Self-Change actions."""

    def __init__(self) -> None:
        self._estop = MockEmergencyStop(stopped=False)
        self.permission_level = PermissionLevel.STANDARD
        self._load_state()

    def _load_state(self) -> None:
        if SAFETY_STATE_FILE.exists():
            try:
                data = json.loads(SAFETY_STATE_FILE.read_text(encoding="utf-8"))
                self._estop.stopped = bool(data.get("kill_switch_active", False))
                lvl = int(data.get("permission_level", PermissionLevel.STANDARD))
                self.permission_level = PermissionLevel(lvl)
            except Exception:
                pass

    def _save_state(self) -> None:
        payload = {
            "kill_switch_active": self._estop.stopped,
            "permission_level": int(self.permission_level),
            "permission_name": self.permission_level.name,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        SAFETY_STATE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @property
    def kill_switch_active(self) -> bool:
        return self._estop.stopped

    def trigger_kill_switch(self, reason: str = "User triggered kill switch") -> Dict[str, Any]:
        self._estop.trigger()
        self._save_state()
        self.log_action("kill_switch_trigger", PermissionLevel.READ_ONLY, True, {"reason": reason})
        return {"ok": True, "kill_switch_active": True, "reason": reason}

    def reset_kill_switch(self, confirmed: bool = False) -> Dict[str, Any]:
        if not confirmed:
            self.log_action("kill_switch_reset", PermissionLevel.ADMIN, False, {"reason": "Missing confirmation"})
            return {"ok": False, "error": "Explicit confirmation required to reset kill switch"}
        self._estop.reset(operator_present=True, confirmed=True)
        self._save_state()
        self.log_action("kill_switch_reset", PermissionLevel.ADMIN, True, {})
        return {"ok": True, "kill_switch_active": False}

    def set_permission_level(self, level: PermissionLevel | str) -> Dict[str, Any]:
        if isinstance(level, str):
            level = PermissionLevel[level.upper()]
        self.permission_level = level
        self._save_state()
        self.log_action("set_permission_level", PermissionLevel.ADMIN, True, {"level": level.name})
        return {"ok": True, "permission_level": level.name}

    def check_allowed(
        self,
        action_name: str,
        required_level: PermissionLevel = PermissionLevel.STANDARD,
        risky: bool = False,
        confirmed: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Enforce kill switch, permission level, and risky-action confirmation, and log every attempt."""
        if self.kill_switch_active:
            self.log_action(action_name, required_level, False, {"blocked": "kill_switch", **(details or {})})
            return {"allowed": False, "reason": "Kill switch is active. Reset kill switch first."}
        if self.permission_level < required_level:
            self.log_action(
                action_name,
                required_level,
                False,
                {"blocked": f"requires_{required_level.name}", "current": self.permission_level.name, **(details or {})},
            )
            return {
                "allowed": False,
                "reason": f"Action '{action_name}' requires {required_level.name} permission (current: {self.permission_level.name}).",
            }
        if risky and not confirmed:
            self.log_action(action_name, required_level, False, {"blocked": "needs_confirmation", **(details or {})})
            return {
                "allowed": False,
                "needs_confirmation": True,
                "reason": f"Risky action '{action_name}' requires explicit user confirmation.",
            }
        self.log_action(action_name, required_level, True, details or {})
        return {"allowed": True}

    def check_authorization(
        self,
        category: str,
        action_name: str,
        human_authorized: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Enforce mandatory human authorization for restricted external/privileged categories."""
        if self.kill_switch_active:
            self.log_action(action_name, PermissionLevel.ADMIN, False, {"blocked": "kill_switch", "category": category, **(details or {})})
            return {"allowed": False, "reason": "Kill switch is active."}
        if category in AUTHORIZATION_REQUIRED_CATEGORIES and not human_authorized:
            desc = AUTHORIZATION_REQUIRED_CATEGORIES[category]
            self.log_action(action_name, PermissionLevel.ADMIN, False, {"blocked": "human_authorization_required", "category": category, **(details or {})})
            return {
                "allowed": False,
                "needs_authorization": True,
                "category": category,
                "reason": f"Human authorization required for: {desc}.",
            }
        self.log_action(action_name, PermissionLevel.STANDARD, True, {"category": category, **(details or {})})
        return {"allowed": True}

    def log_action(
        self,
        action_name: str,
        required_level: PermissionLevel,
        allowed: bool,
        details: Dict[str, Any],
    ) -> None:
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "action": action_name,
            "required_level": required_level.name,
            "current_level": self.permission_level.name,
            "allowed": allowed,
            "details": details,
        }
        with ACTION_LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def recent_logs(self, limit: int = 20) -> List[Dict[str, Any]]:
        if not ACTION_LOG_FILE.exists():
            return []
        lines = ACTION_LOG_FILE.read_text(encoding="utf-8").splitlines()
        return [json.loads(ln) for ln in lines[-limit:] if ln.strip()]
