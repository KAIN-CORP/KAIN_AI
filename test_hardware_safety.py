"""Fail-closed default capability and simulated emergency-stop checks."""

from __future__ import annotations

import yaml
import pytest

from capability_policy import Capability, CapabilityPolicy
from safety.hardware_estop import MockEmergencyStop


def test_sensitive_capabilities_are_locked_by_default(tmp_path) -> None:
    policy = CapabilityPolicy(tmp_path / "grants.json")
    for capability in Capability:
        if capability is Capability.TEXT_CHAT:
            continue
        assert policy.status(capability)["enabled"] is False
        with pytest.raises(PermissionError):
            policy.require(capability, per_action_consent=True)


def test_emergency_stop_starts_stopped_and_requires_confirmed_reset() -> None:
    stop = MockEmergencyStop()
    assert stop.stopped is True
    with pytest.raises(PermissionError, match="active"):
        stop.require_motion_permitted()
    with pytest.raises(PermissionError):
        stop.reset(operator_present=True, confirmed=False)
    stop.reset(operator_present=True, confirmed=True)
    stop.require_motion_permitted()
    stop.trigger()
    with pytest.raises(PermissionError, match="active"):
        stop.require_motion_permitted()


def test_safety_limits_are_explicitly_mock_and_non_actuating() -> None:
    from pathlib import Path

    config = yaml.safe_load((Path(__file__).parent / "safety" / "limits.yaml").read_text())
    assert config["mode"] == "mock"
    assert config["max_force_newtons"] == 0
    assert config["max_speed_m_s"] == 0
