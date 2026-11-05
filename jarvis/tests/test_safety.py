from pathlib import Path
import tempfile
import unittest

from safety.audit_log import AuditLog
from safety.kill_switch import KillSwitch
from safety.permissions import ActionRequest, SafetyDenied, SafetyGate


class SafetyTests(unittest.TestCase):
    def test_unknown_device_needs_approval_and_presence(self) -> None:
        gate = SafetyGate(Path.cwd(), lambda: False, confirm=lambda _message: True)
        request = ActionRequest("mystery", "move", category="unknown")
        with self.assertRaises(SafetyDenied):
            gate.authorize(request)
        self.assertTrue(gate.authorize(ActionRequest("mystery", "move", category="unknown", physical_presence=True, approval_token=True)))

    def test_kill_switch_denies_action(self) -> None:
        gate = SafetyGate(Path.cwd(), lambda: True)
        with self.assertRaises(SafetyDenied):
            gate.authorize(ActionRequest("lamp", "on", permission_level=1))

    def test_hardware_estop_fails_closed(self) -> None:
        gate = SafetyGate(Path.cwd(), lambda: False, hardware_estop=lambda: True)
        with self.assertRaises(SafetyDenied):
            gate.authorize(ActionRequest("lamp", "on", permission_level=1))

    def test_rate_limit_is_per_device_and_stop_always_remains_available(self) -> None:
        gate = SafetyGate(Path.cwd(), lambda: False, max_actions_per_minute=1)
        self.assertTrue(gate.authorize(ActionRequest("lamp", "on", permission_level=1)))
        with self.assertRaises(SafetyDenied):
            gate.authorize(ActionRequest("lamp", "on", permission_level=1))
        stopped_gate = SafetyGate(Path.cwd(), lambda: True, max_actions_per_minute=1)
        self.assertTrue(stopped_gate.authorize(ActionRequest("lamp", "stop", permission_level=0)))
        self.assertTrue(gate.authorize(ActionRequest("other_lamp", "on", permission_level=1)))

    def test_default_safety_gate_writes_audit_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate = SafetyGate(root, lambda: False)
            gate.authorize(ActionRequest("sensor", "read", permission_level=0))
            self.assertTrue((root / "reports" / "audit.jsonl").exists())

    def test_read_only_and_confirmation(self) -> None:
        gate = SafetyGate(Path.cwd(), lambda: False, confirm=lambda _message: True)
        with self.assertRaises(SafetyDenied):
            gate.authorize(ActionRequest("sensor", "write", permission_level=0))
        self.assertTrue(gate.authorize(ActionRequest("plug", "toggle", permission_level=2)))

    def test_workspace_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "work"
            root.mkdir()
            gate = SafetyGate(root, lambda: False)
            self.assertEqual(gate.workspace_path("notes.txt"), root / "notes.txt")
            with self.assertRaises(SafetyDenied):
                gate.workspace_path("../outside.txt")

    def test_audit_redacts_secrets_and_kill_switch_stops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_path = root / "audit.jsonl"
            AuditLog(log_path).write("test", api_key="hidden", message="ok")
            self.assertNotIn("hidden", log_path.read_text(encoding="utf-8"))
            switch = KillSwitch(root / "STOP")
            self.assertFalse(switch.is_active())
            switch.stop()
            self.assertTrue(switch.is_active())


if __name__ == "__main__":
    unittest.main()
