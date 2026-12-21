"""Phase 8: KAIN Safe Self-Improvement

A skill (small Python file + its test) goes through three gates:

1. **Sandbox** - the code and its test are written into
   ``workspace/sandbox/proposals/<id>/`` and pytest runs *there*, never in the
   live ``workspace/skills/`` folder. A failing test is refused outright.
2. **Approve** - nothing is installed until a human calls ``approve(id)``.
   Approving backs up any existing skill file first, so it can be undone.
3. **Rollback** - ``rollback(name)`` restores the previous version of the
   skill, or removes it if there was no previous version.

Every proposal is stored in ``KAIN_STATE/self_improve/proposals/<id>.json``
so the history survives restarts.
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from safety_guard import PermissionLevel, SafetyGuard
from workspaces import CodeWorkspace

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "KAIN_STATE" / "self_improve"
PROPOSALS_DIR = STATE_DIR / "proposals"
BACKUPS_DIR = STATE_DIR / "backups"
SANDBOX_DIR = ROOT / "workspace" / "sandbox" / "proposals"
SKILLS_DIR = ROOT / "workspace" / "skills"

for _d in (PROPOSALS_DIR, BACKUPS_DIR, SANDBOX_DIR, SKILLS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _safe_name(name: str) -> str:
    cleaned = "".join(c for c in name if c.isalnum() or c == "_").lower()
    return cleaned or "skill"


class SelfImprovement:
    """Sandbox -> test -> human Approve -> install, with rollback always available."""

    # pytest 9 does not add the test file's folder to the import path, so a
    # skill could not import itself. This tiny conftest fixes that locally
    # instead of changing any project-wide pytest settings.
    CONFTEST = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
    )

    def __init__(self, safety: Optional[SafetyGuard] = None) -> None:
        self.safety = safety or SafetyGuard()
        conftest = SKILLS_DIR / "conftest.py"
        if not conftest.exists():
            conftest.write_text(self.CONFTEST, encoding="utf-8")

    # ---------------------------------------------------------------- #
    # Propose
    # ---------------------------------------------------------------- #
    def propose(self, name: str, code: str, test_code: str) -> Dict[str, Any]:
        """Write the skill into a throwaway folder, run its test, and record a proposal."""
        gate = self.safety.check_allowed(
            "self_improve_propose", PermissionLevel.STANDARD, details={"skill": name}
        )
        if not gate["allowed"]:
            return {"ok": False, **gate}

        skill = _safe_name(name)
        proposal_id = f"{skill}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        box = SANDBOX_DIR / proposal_id
        box.mkdir(parents=True, exist_ok=True)
        (box / "conftest.py").write_text(self.CONFTEST, encoding="utf-8")

        workspace = CodeWorkspace(box)
        written = workspace.write_file(f"{skill}.py", code)
        if not written.get("ok"):
            return {"ok": False, "stage": "write", "error": written.get("error")}
        written_test = workspace.write_file(f"test_{skill}.py", test_code)
        if not written_test.get("ok"):
            return {"ok": False, "stage": "write_test", "error": written_test.get("error")}

        result = workspace.test_file(f"test_{skill}.py")
        passed = bool(result.get("ok"))
        output = str(result.get("output") or result.get("error") or "")

        proposal = {
            "id": proposal_id,
            "skill": skill,
            "status": "tested" if passed else "refused",
            "passed_tests": passed,
            "test_output": output[-2000:],
            "code": code,
            "test_code": test_code,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "approved_at": None,
            "rolled_back_at": None,
            "sandbox": str(box),
            "installed_path": None,
        }
        self._save(proposal)

        if not passed:
            return {
                "ok": False,
                "stage": "tests",
                "proposal_id": proposal_id,
                "status": "refused",
                "output": output[-1500:],
                "reason": "The skill's own test failed, so it was refused.",
            }
        return {
            "ok": True,
            "proposal_id": proposal_id,
            "status": "tested",
            "needs_approval": True,
            "message": f"Skill '{skill}' passed its tests in the sandbox. Approve it to install.",
            "output": output[-600:],
        }

    # ---------------------------------------------------------------- #
    # Approve / install
    # ---------------------------------------------------------------- #
    def approve(self, proposal_id: str) -> Dict[str, Any]:
        """Install a tested proposal. Requires the human Approve click."""
        proposal = self._load(proposal_id)
        if proposal is None:
            return {"ok": False, "error": f"Unknown proposal: {proposal_id}"}
        if proposal["status"] == "approved":
            return {"ok": True, "status": "approved", "already": True, "path": proposal["installed_path"]}
        if not proposal["passed_tests"]:
            return {"ok": False, "error": "This proposal failed its tests and cannot be installed."}

        # The human's Approve click is the confirmation; ADMIN would make
        # approving impossible at the default permission level.
        gate = self.safety.check_allowed(
            "self_improve_approve",
            PermissionLevel.STANDARD,
            risky=True,
            confirmed=True,
            details={"skill": proposal["skill"], "proposal": proposal_id},
        )
        if not gate["allowed"]:
            return {"ok": False, **gate}

        skill = proposal["skill"]
        target = SKILLS_DIR / f"{skill}.py"
        backup: Optional[Path] = None
        if target.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup = BACKUPS_DIR / f"{skill}.{stamp}.py"
            shutil.copy2(target, backup)

        target.write_text(proposal["code"], encoding="utf-8")
        test_target = SKILLS_DIR / f"test_{skill}.py"
        test_target.write_text(proposal["test_code"], encoding="utf-8")

        proposal.update(
            {
                "status": "approved",
                "approved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "installed_path": str(target),
                "backup_path": str(backup) if backup else None,
            }
        )
        self._save(proposal)
        self.safety.log_action(
            "self_improve_installed",
            PermissionLevel.ADMIN,
            True,
            {"skill": skill, "backup": str(backup) if backup else None},
        )
        return {
            "ok": True,
            "status": "approved",
            "path": str(target),
            "backup": str(backup) if backup else None,
            "message": f"Skill '{skill}' installed. Rollback is available.",
        }

    # ---------------------------------------------------------------- #
    # Rollback
    # ---------------------------------------------------------------- #
    def rollback(self, skill_or_id: str) -> Dict[str, Any]:
        """Undo the newest approval of a skill: restore its backup, or remove it."""
        proposal = None
        if (PROPOSALS_DIR / f"{skill_or_id}.json").exists():
            proposal = self._load(skill_or_id)
        else:
            for item in sorted(self.history(), key=lambda p: p.get("approved_at") or "", reverse=True):
                if item["skill"] == _safe_name(skill_or_id) and item["status"] == "approved":
                    proposal = item
                    break
        if proposal is None:
            return {"ok": False, "error": f"No approved skill matches '{skill_or_id}'."}

        gate = self.safety.check_allowed(
            "self_improve_rollback",
            PermissionLevel.STANDARD,
            risky=True,
            confirmed=True,
            details={"skill": proposal["skill"]},
        )
        if not gate["allowed"]:
            return {"ok": False, **gate}

        skill = proposal["skill"]
        target = SKILLS_DIR / f"{skill}.py"
        test_target = SKILLS_DIR / f"test_{skill}.py"
        backup = Path(proposal["backup_path"]) if proposal.get("backup_path") else None

        if backup and backup.exists():
            shutil.copy2(backup, target)
            restored = "previous version"
        else:
            target.unlink(missing_ok=True)
            test_target.unlink(missing_ok=True)
            restored = "removed (there was no earlier version)"

        proposal["status"] = "rolled_back"
        proposal["rolled_back_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save(proposal)
        self.safety.log_action(
            "self_improve_rolled_back", PermissionLevel.ADMIN, True, {"skill": skill, "restored": restored}
        )
        return {"ok": True, "skill": skill, "restored": restored, "status": "rolled_back"}

    # ---------------------------------------------------------------- #
    # Inspection
    # ---------------------------------------------------------------- #
    def history(self) -> List[Dict[str, Any]]:
        items = []
        for path in sorted(PROPOSALS_DIR.glob("*.json")):
            try:
                items.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return items

    def pending(self) -> List[Dict[str, Any]]:
        return [p for p in self.history() if p["status"] == "tested"]

    # ---------------------------------------------------------------- #
    # Storage helpers
    # ---------------------------------------------------------------- #
    def _save(self, proposal: Dict[str, Any]) -> None:
        (PROPOSALS_DIR / f"{proposal['id']}.json").write_text(
            json.dumps(proposal, indent=2), encoding="utf-8"
        )

    def _load(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        path = PROPOSALS_DIR / f"{proposal_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
