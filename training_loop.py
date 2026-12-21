"""PART 4: Autonomous Learning Mode ('train' / 'stop training').

Runs a budgeted, safe self-improvement loop using:
- BrowserPanel (workspaces.py) + RobotsPolicy (tutor_bridge.py)
- IntakeBuffer / AutonomousBrain (memory.py / core.py)
- Candidate checkpoint evaluation & promotion/rollback
- Source/topic gain tracking & Google Drive/Colab dataset export
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import psutil

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
TRAINING_DIR = ROOT / "training"
BACKUP_DIR = ROOT / "checkpoints_backup"
EXPORT_DIR = ROOT / "exports" / "colab_bundle"
for d in (LOGS_DIR, TRAINING_DIR, BACKUP_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

TRAIN_LOG = LOGS_DIR / "training_loop.jsonl"
DATASET_PATH = TRAINING_DIR / "curated_dataset.jsonl"
GAINS_PATH = TRAINING_DIR / "source_gains.json"
SEEN_HASHES_PATH = TRAINING_DIR / "seen_hashes.json"

BASE_CHECKPOINT = ROOT / "kain_checkpoint.pt"
CANDIDATE_CHECKPOINT = ROOT / "kain_candidate.pt"

CORE_FILES = {"core.py", "network.py", "tokenizer.py", "memory.py", "train.py", "streaming.py"}

FIXED_BENCHMARK_PROBES = [
    "Water boils at one hundred degrees Celsius at sea level.",
    "Python functions are defined using the def keyword and return values.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose.",
]


class TrainingLoop:
    """Controlled self-improvement loop with candidate checkpoints and budgets."""

    def __init__(
        self,
        brain: Any,
        browser: Any,
        code_ws: Any,
        on_state: Optional[Callable[[str], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.brain = brain
        self.browser = browser
        self.code_ws = code_ws
        self.on_state = on_state or (lambda s: None)
        self.on_log = on_log or (lambda m: None)

        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.curiosity_queue: List[str] = [
            "Python programming fundamentals",
            "Artificial intelligence neural networks",
            "Human anatomy and biology",
            "World geography and climate",
        ]
        self.seen_hashes: set[str] = self._load_seen_hashes()
        self.source_gains: Dict[str, float] = self._load_gains()

    def _load_seen_hashes(self) -> set[str]:
        if SEEN_HASHES_PATH.exists():
            try:
                return set(json.loads(SEEN_HASHES_PATH.read_text(encoding="utf-8")))
            except Exception:
                pass
        return set()

    def _save_seen_hashes(self) -> None:
        SEEN_HASHES_PATH.write_text(json.dumps(sorted(self.seen_hashes)), encoding="utf-8")

    def _load_gains(self) -> Dict[str, float]:
        if GAINS_PATH.exists():
            try:
                return json.loads(GAINS_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _save_gains(self) -> None:
        GAINS_PATH.write_text(json.dumps(self.source_gains, indent=2), encoding="utf-8")

    def _log_event(self, event: str, payload: Dict[str, Any]) -> None:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **payload}
        with TRAIN_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.on_log(f"[TRAIN:{event}] {payload.get('summary', '')}")

    def add_interest(self, topic: str) -> None:
        t = topic.strip()
        if t and t not in self.curiosity_queue:
            self.curiosity_queue.insert(0, t)

    def _pick_topic(self) -> str:
        # Prioritize topics/sources with highest recorded gains if any
        if self.curiosity_queue:
            return self.curiosity_queue.pop(0)
        if self.source_gains:
            return max(self.source_gains.items(), key=lambda kv: kv[1])[0]
        return "Computer science basics"

    def _check_budgets(self, start_ts: float, max_seconds: float, min_disk_gb: float = 1.0) -> Optional[str]:
        if self._stop_event.is_set():
            return "kill_switch"
        if time.time() - start_ts > max_seconds:
            return "time_budget"
        free_gb = shutil.disk_usage(str(ROOT)).free / (1024 ** 3)
        if free_gb < min_disk_gb:
            return "disk_budget"
        if psutil.cpu_percent(interval=0.1) > 92.0:
            time.sleep(1.5)
        return None

    def _quality_filter(self, raw_text: str) -> Optional[str]:
        lines = [ln.strip() for ln in raw_text.splitlines() if len(ln.strip()) > 35]
        cleaned = "\n".join(lines)[:3000].strip()
        if len(cleaned) < 120:
            return None
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if digest in self.seen_hashes:
            return None
        self.seen_hashes.add(digest)
        self._save_seen_hashes()
        return cleaned

    def _benchmark_loss(self) -> float:
        losses = [self.brain.evaluate_loss(p) for p in FIXED_BENCHMARK_PROBES]
        return sum(losses) / len(losses)

    def _backup_checkpoint(self, src: Path) -> Optional[Path]:
        if not src.exists():
            return None
        dst = BACKUP_DIR / f"{src.stem}_{int(time.time())}.pt"
        shutil.copy2(src, dst)
        return dst

    def run_one_cycle(self, topic: Optional[str] = None, offline_text: Optional[str] = None) -> Dict[str, Any]:
        """Execute one full learning cycle: browse -> filter -> dataset -> quiz -> candidate train -> promote/rollback."""
        chosen = topic or self._pick_topic()
        self.on_state("training")
        self._log_event("cycle_start", {"topic": chosen, "summary": f"Topic: {chosen}"})

        clean_text = None
        source_url = "offline://local"
        if offline_text:
            clean_text = self._quality_filter(offline_text)
        else:
            wiki_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(chosen.replace(' ', '_'))}"
            # Respect robots.txt via tutor_bridge.RobotsPolicy if available
            allowed = True
            try:
                from tutor_bridge import RobotsPolicy
                allowed = RobotsPolicy().allowed(wiki_url)
            except Exception:
                allowed = True

            if allowed:
                snap = self.browser.open_url(wiki_url)
                if snap.get("ok") and snap.get("text"):
                    clean_text = self._quality_filter(snap["text"])
                    source_url = snap.get("url", wiki_url)

        if not clean_text:
            self._log_event("cycle_skip", {"topic": chosen, "summary": "No new quality text extracted"})
            return {"ok": False, "topic": chosen, "reason": "no_new_quality_text"}

        # Save curated sample for local + Colab dataset
        with DATASET_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"topic": chosen, "source": source_url, "text": clean_text}) + "\n")

        # Teacher quiz probe
        quiz_q = f"Summarize the key idea of {chosen}:"
        quiz_reply = self.brain.generate(quiz_q, max_new_tokens=24, temperature=0.0)

        # Backup and clone candidate checkpoint
        if BASE_CHECKPOINT.exists():
            self._backup_checkpoint(BASE_CHECKPOINT)
            self.brain.save_checkpoint(str(CANDIDATE_CHECKPOINT))

        before_loss = self._benchmark_loss()
        self.brain.feed_text(clean_text[:1200], epochs=1, domain=chosen[:30])
        self.brain.save_checkpoint(str(CANDIDATE_CHECKPOINT))
        after_loss = self._benchmark_loss()

        gain = before_loss - after_loss
        promoted = after_loss < before_loss
        if promoted:
            if CANDIDATE_CHECKPOINT.exists():
                shutil.copy2(CANDIDATE_CHECKPOINT, BASE_CHECKPOINT)
            self.source_gains[chosen] = round(self.source_gains.get(chosen, 0.0) + gain, 6)
            self._save_gains()
        else:
            if BASE_CHECKPOINT.exists():
                self.brain.load_checkpoint(str(BASE_CHECKPOINT))

        res = {
            "ok": True,
            "topic": chosen,
            "source": source_url,
            "before_loss": round(before_loss, 4),
            "after_loss": round(after_loss, 4),
            "promoted": promoted,
            "quiz_sample": quiz_reply[:80],
        }
        self._log_event("cycle_end", {**res, "summary": f"promoted={promoted} loss {before_loss:.3f}->{after_loss:.3f}"})
        return res

    def start(self, max_seconds: float = 300.0) -> Dict[str, Any]:
        if self._running:
            return {"ok": True, "message": "Training mode is already running."}
        self._stop_event.clear()
        self._running = True
        self.on_state("training")

        def _worker():
            start_ts = time.time()
            try:
                while not self._stop_event.is_set():
                    stop_reason = self._check_budgets(start_ts, max_seconds)
                    if stop_reason:
                        self._log_event("stopped", {"reason": stop_reason, "summary": stop_reason})
                        break
                    self.run_one_cycle()
                    time.sleep(2.0)
            finally:
                self._running = False
                self.on_state("standby")

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        return {"ok": True, "message": "Training mode started."}

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        self._running = False
        self.on_state("standby")
        return {"ok": True, "message": "Training mode stopped."}

    def propose_skill(self, name: str, code: str, test_code: str, approved: bool = False) -> Dict[str, Any]:
        """Write a skill + test inside workspace/skills/, run pytest, and register only if approved."""
        safe = "".join(c for c in name if c.isalnum() or c == "_").lower() or "skill"
        self.code_ws.write_file(f"skills/{safe}.py", code)
        self.code_ws.write_file(f"skills/test_{safe}.py", test_code)
        test_res = self.code_ws.test_file(f"skills/test_{safe}.py")
        if not test_res.get("ok"):
            return {"ok": False, "stage": "tests", "output": test_res.get("output", test_res.get("error"))}
        if not approved:
            return {"ok": False, "needs_permit": True, "message": f"Skill '{safe}' passed tests. Approve installation?"}
        return {"ok": True, "message": f"Skill '{safe}' tested and approved."}

    def export_for_colab(self, target_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Bundle curated dataset + Colab GPU training script for Google Drive."""
        out_dir = Path(target_dir) if target_dir else EXPORT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        ds_dest = out_dir / "curated_dataset.jsonl"
        if DATASET_PATH.exists():
            shutil.copy2(DATASET_PATH, ds_dest)
        else:
            ds_dest.write_text("", encoding="utf-8")

        colab_py = out_dir / "kain_colab_train.py"
        colab_py.write_text(
            '"""Run this script on Google Colab (GPU) with your exported curated_dataset.jsonl."""\n'
            "import json\nfrom pathlib import Path\n"
            "from core import AutonomousBrain\n\n"
            "brain = AutonomousBrain.from_checkpoint('kain_checkpoint.pt')\n"
            "for line in Path('curated_dataset.jsonl').read_text(encoding='utf-8').splitlines():\n"
            "    if line.strip():\n"
            "        row = json.loads(line)\n"
            "        brain.feed_text(row['text'], epochs=2, domain=row.get('topic', 'colab'))\n"
            "brain.save_checkpoint('kain_checkpoint_colab.pt')\n"
            "print('Colab GPU training complete!')\n",
            encoding="utf-8",
        )
        return {"ok": True, "export_dir": str(out_dir), "files": [str(ds_dest), str(colab_py)]}
