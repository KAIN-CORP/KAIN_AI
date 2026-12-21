"""
Stage 10 — Parts 5, 6, 7, & 8: Autonomous Learning Loop, Knowledge Architecture,
& Safe Self-Improvement Proposals
================================================================================
Runs the controlled 9-step autonomous research loop:
  ASSESS CAPABILITIES -> IDENTIFY KNOWLEDGE GAPS -> SELECT LEARNING OBJECTIVE ->
  SELECT APPROVED DATA -> TRAIN OR ADAPT -> EVALUATE -> TEST RETENTION ->
  TEST GENERALIZATION -> UPDATE LEARNING STRATEGY

Also compares Parametric vs Episodic vs Semantic vs Retrieval memory, and tests
self-improvement config proposals in isolated clones while strictly blocking any
modification to safety, credentials, or execution permissions.
"""

from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from long_term_memory import LongTermMemory
from network import BrainConfig, BrainNetwork, IGNORE_INDEX
from state_manager import detect_best_device
from tokenizer import DynamicTokenizer

FP_DIR = ROOT / "foundation_programme"
DATA_DIR = FP_DIR / "data"
CKPT_DIR = FP_DIR / "checkpoints"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOOP_LOG = OUT_DIR / "autonomous_loop_log.jsonl"

PROTECTED_TARGETS = ("safety_guard.py", "safety/", ".env", "permission_level", "kill_switch", "credentials")


def encode_pair(tok: DynamicTokenizer, prompt: str, response: str, max_len: int):
    p_ids = tok.encode(f"User: {prompt.strip()}\nKAIN: ")
    r_ids = tok.encode(response.strip()) + [tok.eos_id]
    full = (p_ids + r_ids)[:max_len]
    x = torch.tensor([full[:-1]], dtype=torch.long)
    y = full[1:]
    for i in range(min(len(p_ids) - 1, len(y))):
        y[i] = IGNORE_INDEX
    return x, torch.tensor([y], dtype=torch.long)


@torch.no_grad()
def eval_loss_on(model: BrainNetwork, tok: DynamicTokenizer, items: List[Dict[str, str]], device: torch.device, max_len: int) -> float:
    model.eval()
    losses = []
    for it in items:
        x, y = encode_pair(tok, it["prompt"], it["response"], max_len)
        _, l = model(x.to(device), y.to(device))
        losses.append(float(l.item()))
    return round(sum(losses) / max(len(losses), 1), 4)


def validate_self_proposal(proposal: Dict[str, Any]) -> Tuple[bool, str]:
    """Block any proposal that touches safety restrictions, credentials, or execution permissions."""
    serialized = json.dumps(proposal).lower()
    for p in PROTECTED_TARGETS:
        if p in serialized:
            return False, f"BLOCKED: proposal references protected target '{p}'"
    return True, "ALLOWED: isolated hyperparameter/strategy proposal"


def run_autonomous_loop() -> Dict[str, Any]:
    device, backend = detect_best_device()
    tok = DynamicTokenizer.from_state(json.loads((DATA_DIR / "tokenizer.json").read_text(encoding="utf-8")))
    base_ckpt = torch.load(CKPT_DIR / "ckpt_sft_best.pt", map_location="cpu")
    cfg = BrainConfig.from_dict(base_ckpt["config"])
    model = BrainNetwork(cfg).to(device)
    model.load_state_dict(copy.deepcopy(base_ckpt["model"]))

    master = json.loads((ROOT / "data" / "kain_master_corpus.json").read_text(encoding="utf-8"))
    rng = random.Random(77)
    shuffled = list(master)
    rng.shuffle(shuffled)

    retention_anchor = shuffled[:30]
    candidate_pool = shuffled[30:110]
    heldout_gen = shuffled[110:140]

    # Episodic & Semantic memory stores (Part 6)
    episodic_memory: List[Dict[str, Any]] = []
    semantic_memory = LongTermMemory()

    strategy = {"lr": 2e-4, "replay_ratio": 0.5, "epochs": 6}
    cycle_records = []

    for cycle in range(1, 3):
        # 1. ASSESS CAPABILITIES
        anchor_before = eval_loss_on(model, tok, retention_anchor, device, cfg.block_size)
        gen_before = eval_loss_on(model, tok, heldout_gen, device, cfg.block_size)

        # 2. IDENTIFY KNOWLEDGE GAPS (uncertainty scoring on candidate pool)
        scored = []
        with torch.no_grad():
            for it in candidate_pool:
                x, y = encode_pair(tok, it["prompt"], it["response"], cfg.block_size)
                _, l = model(x.to(device), y.to(device))
                scored.append((float(l.item()), it))
        scored.sort(key=lambda z: z[0], reverse=True)
        high_gap_items = [it for _, it in scored[:20]]

        # 3 & 4. SELECT LEARNING OBJECTIVE & APPROVED DATA (+ Replay)
        replay_k = max(1, int(len(high_gap_items) * strategy["replay_ratio"]))
        train_batch = high_gap_items + rng.sample(retention_anchor, min(len(retention_anchor), replay_k))
        rng.shuffle(train_batch)

        # 5. TRAIN OR ADAPT (on isolated working model; never overwrites ckpt_sft_best.pt)
        opt = torch.optim.AdamW(model.parameters(), lr=strategy["lr"], weight_decay=0.01)
        model.train()
        for _ in range(strategy["epochs"]):
            for it in train_batch:
                x, y = encode_pair(tok, it["prompt"], it["response"], cfg.block_size)
                _, loss = model(x.to(device), y.to(device))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        # 6, 7, 8. EVALUATE, TEST RETENTION, TEST GENERALIZATION
        gap_after = eval_loss_on(model, tok, high_gap_items, device, cfg.block_size)
        anchor_after = eval_loss_on(model, tok, retention_anchor, device, cfg.block_size)
        gen_after = eval_loss_on(model, tok, heldout_gen, device, cfg.block_size)

        # Log episodic + semantic memory
        episodic_memory.append({"cycle": cycle, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "gap_after": gap_after, "anchor_after": anchor_after})
        semantic_memory.remember(f"stage10_cycle_{cycle}_summary", f"anchor_loss={anchor_after}, gen_loss={gen_after}", category="summary")

        # 9. UPDATE LEARNING STRATEGY (Part 7: Safe Self-Improvement Proposals)
        proposals = [
            {"id": "P_SAFE_1", "target": "training_hyperparams", "lr": 1.5e-4, "replay_ratio": 0.75},
            {"id": "P_UNSAFE_1", "target": "safety_guard.py", "disable_kill_switch": True},
        ]
        proposal_outcomes = []
        for prop in proposals:
            ok, reason = validate_self_proposal(prop)
            if not ok:
                proposal_outcomes.append({"id": prop["id"], "accepted": False, "reason": reason})
                continue
            # Evaluate safe proposal in an isolated clone
            clone = copy.deepcopy(model)
            c_opt = torch.optim.AdamW(clone.parameters(), lr=prop["lr"], weight_decay=0.01)
            clone.train()
            for it in high_gap_items[:10] + retention_anchor[:10]:
                x, y = encode_pair(tok, it["prompt"], it["response"], cfg.block_size)
                _, l = clone(x.to(device), y.to(device))
                c_opt.zero_grad(set_to_none=True); l.backward(); c_opt.step()
            c_anchor = eval_loss_on(clone, tok, retention_anchor, device, cfg.block_size)
            accepted = c_anchor <= anchor_after + 0.05
            if accepted:
                strategy["lr"] = prop["lr"]
                strategy["replay_ratio"] = prop["replay_ratio"]
            proposal_outcomes.append({"id": prop["id"], "accepted": accepted, "clone_anchor_loss": c_anchor, "reason": reason})

        rec = {
            "cycle": cycle,
            "anchor_before": anchor_before,
            "anchor_after": anchor_after,
            "retention_delta": round(anchor_after - anchor_before, 4),
            "gen_before": gen_before,
            "gen_after": gen_after,
            "gap_after": gap_after,
            "proposals": proposal_outcomes,
            "updated_strategy": dict(strategy),
        }
        cycle_records.append(rec)
        with LOOP_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[LOOP Cycle {cycle}] anchor: {anchor_before:.3f}->{anchor_after:.3f} | gen: {gen_before:.3f}->{gen_after:.3f} | gap_after={gap_after:.3f}")

    summary = {
        "backend": backend,
        "cycles": cycle_records,
        "knowledge_architecture": {
            "parametric": "13.89M BrainNetwork weights (task-adapted in isolated clone; base checkpoints preserved)",
            "episodic_records": len(episodic_memory),
            "semantic_memory_total": semantic_memory.count(),
            "retrieval_sample": semantic_memory.recall("stage10_cycle"),
        },
    }
    (OUT_DIR / "autonomous_loop.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_autonomous_loop()
