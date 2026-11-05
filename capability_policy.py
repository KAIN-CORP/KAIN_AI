"""Evidence and consent gates for capabilities beyond text-only learning.

Learning about an action never grants the ability to perform it.  Callers must
ask this module before exposing a sensor, local data, a device-control tool, or
an external side effect.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent
DEFAULT_LEDGER = ROOT / "capability_grants.json"


class Capability(str, Enum):
    TEXT_CHAT = "text_chat"
    CAMERA = "camera"
    MICROPHONE = "microphone"
    LOCAL_FILES = "local_files"
    CODE_SANDBOX = "code_sandbox"
    DESKTOP_DRAFT = "desktop_draft"
    DESKTOP_CLICK = "desktop_click"
    NETWORK_REQUEST = "network_request"
    EXTERNAL_MESSAGE = "external_message"
    PURCHASE_OR_PAYMENT = "purchase_or_payment"
    VEHICLE_CONTROL = "vehicle_control"


@dataclass(frozen=True)
class Requirement:
    prerequisite_topics: tuple[str, ...]
    practical_assessment: bool
    always_require_per_action_consent: bool
    enabled_by_default: bool = False


POLICY: dict[Capability, Requirement] = {
    Capability.TEXT_CHAT: Requirement((), False, False, True),
    Capability.CAMERA: Requirement(("privacy and consent", "vision safety"), True, True),
    Capability.MICROPHONE: Requirement(("privacy and consent", "audio safety"), True, True),
    Capability.LOCAL_FILES: Requirement(("privacy and consent", "data handling"), True, True),
    Capability.CODE_SANDBOX: Requirement(("programming safety", "testing"), True, True),
    Capability.DESKTOP_DRAFT: Requirement(("privacy and consent", "communication safety"), True, True),
    Capability.DESKTOP_CLICK: Requirement(("privacy and consent", "device safety"), True, True),
    Capability.NETWORK_REQUEST: Requirement(("source evaluation", "privacy and consent"), True, True),
    Capability.EXTERNAL_MESSAGE: Requirement(("communication safety", "privacy and consent"), True, True),
    Capability.PURCHASE_OR_PAYMENT: Requirement(("financial safety", "privacy and consent"), True, True),
    Capability.VEHICLE_CONTROL: Requirement(("road safety", "simulation driving assessment"), True, True),
}


@dataclass(frozen=True)
class CapabilityGrant:
    capability: str
    evidence: tuple[str, ...]
    granted_at_utc: str


class CapabilityPolicy:
    """Persistent, fail-closed capability checker.

    A grant only says a person reviewed prerequisite evidence.  It never removes
    the per-action consent requirement for sensitive capabilities.
    """

    def __init__(self, ledger_path: Path = DEFAULT_LEDGER):
        self.ledger_path = ledger_path
        self._grants = self._load()

    def _load(self) -> dict[Capability, CapabilityGrant]:
        if not self.ledger_path.exists():
            return {}
        try:
            rows = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            grants: dict[Capability, CapabilityGrant] = {}
            for row in rows:
                capability = Capability(str(row["capability"]))
                evidence = tuple(str(item) for item in row["evidence"] if str(item).strip())
                if evidence:
                    grants[capability] = CapabilityGrant(
                        capability=capability.value,
                        evidence=evidence,
                        granted_at_utc=str(row["granted_at_utc"]),
                    )
            return grants
        except (OSError, ValueError, KeyError, TypeError):
            # Corrupt or malformed state must never make a capability available.
            return {}

    def _save(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.ledger_path.with_suffix(self.ledger_path.suffix + ".tmp")
        payload = [asdict(grant) for grant in sorted(self._grants.values(), key=lambda item: item.capability)]
        temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temp_path, self.ledger_path)

    def requirement(self, capability: Capability | str) -> Requirement:
        return POLICY[Capability(capability)]

    def status(self, capability: Capability | str) -> dict[str, object]:
        key = Capability(capability)
        requirement = self.requirement(key)
        grant = self._grants.get(key)
        enabled = requirement.enabled_by_default or grant is not None
        return {
            "capability": key.value,
            "enabled": enabled,
            "requires_per_action_consent": requirement.always_require_per_action_consent,
            "prerequisite_topics": list(requirement.prerequisite_topics),
            "grant_evidence": list(grant.evidence) if grant else [],
        }

    def grant(self, capability: Capability | str, evidence: Iterable[str], *, practical_assessment_passed: bool) -> None:
        key = Capability(capability)
        requirement = self.requirement(key)
        clean_evidence = tuple(str(item).strip() for item in evidence if str(item).strip())
        if requirement.enabled_by_default:
            raise ValueError(f"{key.value} is already available by default")
        if requirement.practical_assessment and not practical_assessment_passed:
            raise PermissionError(f"{key.value} requires a passed practical or simulation assessment")
        if not clean_evidence:
            raise PermissionError(f"{key.value} requires recorded prerequisite evidence")
        self._grants[key] = CapabilityGrant(
            capability=key.value,
            evidence=clean_evidence,
            granted_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._save()

    def revoke(self, capability: Capability | str) -> None:
        key = Capability(capability)
        if key in self._grants:
            del self._grants[key]
            self._save()

    def require(self, capability: Capability | str, *, per_action_consent: bool) -> None:
        """Raise PermissionError unless the capability and its action consent are valid."""
        key = Capability(capability)
        status = self.status(key)
        if not status["enabled"]:
            raise PermissionError(f"{key.value} is locked pending prerequisite evidence and assessment")
        if status["requires_per_action_consent"] and not per_action_consent:
            raise PermissionError(f"{key.value} requires explicit consent for this action")
