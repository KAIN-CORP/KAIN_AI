"""
End-to-End Verification for KAIN Core Philosophy & Autonomous Learning Directive
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from autonomous_core import AutonomousCore
from safety_guard import AUTHORIZATION_REQUIRED_CATEGORIES, SafetyGuard

sg = SafetyGuard()
sg.reset_kill_switch(confirmed=True)
core = AutonomousCore(safety=sg)

# 1. Human-directed objectives persist across restarts
obj = core.add_human_objective("Investigate efficient sorting algorithms in Python", priority="high")
core2 = AutonomousCore(safety=sg)
assert any(o["id"] == obj["id"] for o in core2.pending_objectives()), "Objective did not persist!"
print("[PASS] 1. Human objective persisted across restart:", obj["id"])

# 2. Isolated sandbox experimentation (pass + failure learning)
exp_ok = core.run_experiment("sort_bench", "data=[5,2,9,1]\nassert sorted(data)==[1,2,5,9]\nprint('sort verified')")
assert exp_ok["ok"] is True and "sort verified" in exp_ok["stdout"]
exp_fail = core.run_experiment("bad_hypothesis", "raise RuntimeError('intentional hypothesis failure')")
assert exp_fail["ok"] is False and "intentional hypothesis failure" in exp_fail["stderr"]
print("[PASS] 2. Isolated sandbox recorded both passing and failing experiments.")

# 3. Autonomous study & persistent memory
st = core.study_approved_source("Timsort", "Python uses Timsort, a hybrid merge/insertion sort with O(n log n) worst case.", "Python Docs")
assert st["ok"] is True
assert len(core.memory.recall("Timsort")) >= 1
print("[PASS] 3. Autonomous study stored in LongTermMemory & skill index.")

# 4. Checkpoint preservation (reject regression, accept improvement)
rej = core.evaluate_candidate(baseline_loss=2.73, candidate_loss=3.10, candidate_name="bad_cand")
acc = core.evaluate_candidate(baseline_loss=2.73, candidate_loss=2.55, candidate_name="good_cand")
assert rej["promoted"] is False and acc["promoted"] is True
print("[PASS] 4. Checkpoint gate preserves best checkpoint on regression.")

# 5. All 9 restricted categories require human authorization + Kill Switch halts all
for cat in AUTHORIZATION_REQUIRED_CATEGORIES:
    res = sg.check_authorization(cat, f"test_{cat}", human_authorized=False)
    assert res["allowed"] is False and res.get("needs_authorization") is True, f"Category {cat} was not gated!"
sg.trigger_kill_switch("Directive verification test")
blocked = core.run_experiment("blocked_by_estop", "print('should not run')")
assert blocked["ok"] is False
sg.reset_kill_switch(confirmed=True)
print("[PASS] 5. All 9 restricted categories gated & Emergency Kill Switch verified.")

core.complete_objective(obj["id"], "Verified Timsort + sandbox + safety gates.")
print("ALL AUTONOMOUS DIRECTIVE CHECKS PASSED!")
