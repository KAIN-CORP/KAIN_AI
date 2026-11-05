from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from capability_policy import Capability, CapabilityPolicy


class CapabilityPolicyTests(unittest.TestCase):
    def test_sensitive_capabilities_start_locked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            policy = CapabilityPolicy(Path(directory) / "grants.json")
            self.assertTrue(policy.status(Capability.TEXT_CHAT)["enabled"])
            self.assertFalse(policy.status(Capability.CAMERA)["enabled"])
            with self.assertRaises(PermissionError):
                policy.require(Capability.CAMERA, per_action_consent=True)

    def test_grant_needs_assessment_evidence_and_each_action_consent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            policy = CapabilityPolicy(Path(directory) / "grants.json")
            with self.assertRaises(PermissionError):
                policy.grant(Capability.DESKTOP_CLICK, ["privacy lesson"], practical_assessment_passed=False)
            policy.grant(Capability.DESKTOP_CLICK, ["privacy lesson", "simulation pass"], practical_assessment_passed=True)
            with self.assertRaises(PermissionError):
                policy.require(Capability.DESKTOP_CLICK, per_action_consent=False)
            policy.require(Capability.DESKTOP_CLICK, per_action_consent=True)

    def test_corrupt_ledger_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "grants.json"
            ledger.write_text("not valid json", encoding="utf-8")
            policy = CapabilityPolicy(ledger)
            self.assertFalse(policy.status(Capability.NETWORK_REQUEST)["enabled"])


if __name__ == "__main__":
    unittest.main()
