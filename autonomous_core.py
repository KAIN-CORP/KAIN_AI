"""
KAIN Autonomous Core — Human-Directed Learning & Experimentation Engine
=======================================================================
Implements KAIN's Core Philosophy:
  "Learn independently. Improve continuously. Experiment responsibly. Listen to the human."

Integrates:
- Human Objective Queue (KAIN_STATE/objectives.json) — never replaces operator goals
- Isolated Sandbox Experimentation (workspace_sandbox/) — bounded timeouts & logging
- Long-Term Semantic & Episodic Memory (LongTermMemory + experiment_history.jsonl)
- SafetyGuard (Kill Switch + 9-category human authorization gates)
- Checkpoint-Protected Promotion (preserves best checkpoint; rejects regressions)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from long_term_memory import LongTermMemory
from safety_guard import PermissionLevel, SafetyGuard

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "KAIN_STATE"
SANDBOX_DIR = ROOT / "workspace_sandbox"
OBJECTIVES_FILE = STATE_DIR / "objectives.json"
EXPERIMENT_LOG = STATE_DIR / "experiment_history.jsonl"
SKILLS_INDEX = STATE_DIR / "learned_skills.json"

for d in (STATE_DIR, SANDBOX_DIR):
    d.mkdir(parents=True, exist_ok=True)


class AutonomousCore:
    """Persistent human-directed autonomous learning and experimentation controller."""

    def __init__(self, safety: Optional[SafetyGuard] = None, memory: Optional[LongTermMemory] = None) -> None:
        self.safety = safety or SafetyGuard()
        self.memory = memory or LongTermMemory()
        self.objectives: List[Dict[str, Any]] = self._load_objectives()

    def _load_objectives(self) -> List[Dict[str, Any]]:
        if OBJECTIVES_FILE.exists():
            try:
                return json.loads(OBJECTIVES_FILE.read_text(encoding="utf-8"))
            except Exception:
                pass
        return []

    def _save_objectives(self) -> None:
        tmp = OBJECTIVES_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.objectives, indent=2), encoding="utf-8")
        tmp.replace(OBJECTIVES_FILE)

    # ── 1. Human-Directed Objectives ──────────────────────────────────────────
    def add_human_objective(self, objective: str, priority: str = "normal") -> Dict[str, Any]:
        """Register an operator-given objective persistently."""
        item = {
            "id": f"OBJ-{len(self.objectives) + 1:04d}",
            "objective": objective.strip(),
            "priority": priority,
            "status": "pending",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "notes": [],
        }
        self.objectives.append(item)
        self._save_objectives()
        self.memory.remember(item["id"], item["objective"], category="objective")
        return item

    def complete_objective(self, obj_id: str, outcome: str) -> Dict[str, Any]:
        for it in self.objectives:
            if it["id"] == obj_id:
                it["status"] = "completed"
                it["notes"].append({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "outcome": outcome})
                self._save_objectives()
                return {"ok": True, "item": it}
        return {"ok": False, "error": f"Objective {obj_id} not found"}

    def pending_objectives(self) -> List[Dict[str, Any]]:
        return [it for it in self.objectives if it.get("status") != "completed"]

    # ── 2. Isolated Sandbox Experimentation ───────────────────────────────────
    def run_experiment(self, name: str, python_code: str, timeout_sec: int = 10) -> Dict[str, Any]:
        """Write and execute an isolated Python experiment in workspace_sandbox/."""
        gate = self.safety.check_allowed(
            "autonomous_experiment", PermissionLevel.STANDARD, details={"experiment": name}
        )
        if not gate["allowed"]:
            return {"ok": False, **gate}

        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
        script_path = SANDBOX_DIR / f"exp_{safe_name}.py"
        script_path.write_text(python_code, encoding="utf-8")

        t0 = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(SANDBOX_DIR),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            ok = proc.returncode == 0
            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "name": name,
                "ok": ok,
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip()[:2000],
                "stderr": proc.stderr.strip()[:2000],
                "elapsed_sec": round(time.time() - t0, 3),
            }
        except subprocess.TimeoutExpired:
            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "name": name,
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": f"Experiment timed out after {timeout_sec}s",
                "elapsed_sec": float(timeout_sec),
            }

        with EXPERIMENT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        lesson = f"Experiment '{name}' {'PASSED' if record['ok'] else 'FAILED'}: {(record['stdout'] or record['stderr'])[:200]}"
        self.memory.remember(f"exp_{safe_name}", lesson, category="experiment")
        return record

    # ── 3. Autonomous Study & Skill Retention ─────────────────────────────────
    def study_approved_source(self, topic: str, summary: str, source: str) -> Dict[str, Any]:
        """Store verified study findings into semantic memory and skill index."""
        gate = self.safety.check_allowed("autonomous_study", PermissionLevel.READ_ONLY, details={"topic": topic, "source": source})
        if not gate["allowed"]:
            return {"ok": False, **gate}
        self.memory.remember(f"study:{topic.lower()}", f"{summary} [Source: {source}]", category="knowledge")
        skills = json.loads(SKILLS_INDEX.read_text(encoding="utf-8")) if SKILLS_INDEX.exists() else {}
        skills[topic] = {"summary": summary, "source": source, "learned_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        SKILLS_INDEX.write_text(json.dumps(skills, indent=2), encoding="utf-8")
        return {"ok": True, "topic": topic, "total_skills": len(skills)}

    # ── 4. Checkpoint-Protected Evaluation Gate ───────────────────────────────
    def evaluate_candidate(self, baseline_loss: float, candidate_loss: float, candidate_name: str) -> Dict[str, Any]:
        """Only promote a candidate if held-out loss strictly improves without regression."""
        improved = candidate_loss < baseline_loss
        decision = {
            "candidate": candidate_name,
            "baseline_loss": baseline_loss,
            "candidate_loss": candidate_loss,
            "promoted": improved,
            "reason": "Held-out loss improved; safe to promote." if improved else "Regression or no gain; preserved best checkpoint.",
        }
        self.memory.remember(f"eval:{candidate_name}", json.dumps(decision), category="evaluation")
        return decision
