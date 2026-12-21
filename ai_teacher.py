"""
KAIN AI Teacher System
======================
Uses an external AI (via OpenRouter API) as an automated teacher:
1. AI Teacher generates high-quality Q&A training pairs on a topic.
2. KAIN is trained on those pairs using Target-Masked SFT.
3. KAIN is benchmarked on the topic.
4. Failed questions are sent back to the AI Teacher for remedial lessons.
5. Cycle repeats until KAIN passes, then advances to the next topic.

Setup:
  1. Revoke your old key at https://openrouter.ai/keys
  2. Paste your NEW key in .env file (OPENROUTER_API_KEY=sk-or-v1-...)
  3. Run: python ai_teacher.py
"""

import json
import logging
import os
import sys
import time
import urllib.request
import urllib.parse
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Load .env securely ────────────────────────────────────────────────────────
env_path = ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
TEACHER_MODEL = os.environ.get("AI_TEACHER_MODEL", "anthropic/claude-3.5-sonnet")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

from core import AutonomousBrain
from network import IGNORE_INDEX
from tokenizer import PAD_ID
from kain_instruct_trainer import InstructDataset
from state_manager import detect_best_device, save_latest_pointer, load_latest_pointer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(str(ROOT / "ai_teacher.log"), encoding="utf-8"),
    ]
)
log = logging.getLogger("ai_teacher")

# ── Curriculum Topics ─────────────────────────────────────────────────────────
CURRICULUM = [
    "World Geography and Capitals",
    "Physics and Newton's Laws",
    "Chemistry and the Periodic Table",
    "Biology and DNA",
    "Mathematics and Algebra",
    "Python Programming Basics",
    "World History: Ancient Civilizations",
    "World History: Modern Era",
    "Philosophy and Logic",
    "Astronomy and Space Science",
    "Computer Science Fundamentals",
    "Economics and Finance Basics",
    "Human Anatomy and Health",
    "Environmental Science and Climate",
    "Literature and Language Arts",
]

# ── OpenRouter API Call ────────────────────────────────────────────────────────
def call_teacher(messages: List[Dict[str, str]], max_tokens: int = 2000, retries: int = 5) -> str:
    """Call the AI Teacher via OpenRouter API with automatic retry on network errors."""
    if not API_KEY or API_KEY == "PASTE_YOUR_NEW_KEY_HERE":
        raise ValueError(
            "\n\n[AI TEACHER] No valid API key found!\n"
            "Please open d:\\KAIN CORP\\KAIN_AI\\.env\n"
            "and paste your new OpenRouter key after OPENROUTER_API_KEY=\n"
        )

    payload = json.dumps({
        "model": TEACHER_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }).encode("utf-8")

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                OPENROUTER_URL,
                data=payload,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://kain-ai.local",
                    "X-Title": "KAIN AI Teacher",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw_bytes = resp.read()
            result = json.loads(raw_bytes.decode("utf-8"))
            return result["choices"][0]["message"]["content"].strip()
        except Exception as e:
            wait = 5 * attempt
            log.warning(f"[TEACHER] API call failed (attempt {attempt}/{retries}): {e}. Retrying in {wait}s...")
            time.sleep(wait)

    raise RuntimeError(f"[TEACHER] API call failed after {retries} retries.")


def _parse_json_pairs(raw: str) -> List[Dict[str, str]]:
    """Robustly extract a JSON list of {prompt, response} pairs from model output."""
    cleaned = raw.strip()
    if "```" in cleaned:
        # Strip markdown fences like ```json ... ```
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    for candidate in (cleaned,):
        try:
            data = json.loads(candidate)
            if isinstance(data, list):
                return [p for p in data if isinstance(p, dict) and "prompt" in p and "response" in p]
        except Exception:
            pass

    if "[" in cleaned and "]" in cleaned:
        try:
            start = cleaned.index("[")
            end = cleaned.rindex("]") + 1
            data = json.loads(cleaned[start:end])
            if isinstance(data, list):
                return [p for p in data if isinstance(p, dict) and "prompt" in p and "response" in p]
        except Exception as e:
            log.error(f"[TEACHER] Failed to parse JSON array: {e}")
    else:
        log.error("[TEACHER] Failed to parse training pairs: no JSON array found")
    return []


# ── Generate Training Pairs ───────────────────────────────────────────────────
def generate_training_pairs(topic: str, count: int = 20) -> List[Dict[str, str]]:
    """Ask the AI Teacher to generate Q&A training pairs for a topic."""
    log.info(f"[TEACHER] Generating {count} training pairs for: '{topic}'")
    system_msg = (
        "You are an expert AI curriculum designer. Your job is to generate "
        "precise, factual, and concise question-answer pairs to train a small "
        "neural language model. Each answer must be a single clear sentence or "
        "two, completely factual, with no ambiguity. Output ONLY valid JSON — "
        "a list of objects with 'prompt' and 'response' keys. No markdown, no "
        "code blocks, no extra text — just the raw JSON array."
    )
    user_msg = (
        f"Generate exactly {count} diverse, factual Q&A pairs about: {topic}\n\n"
        "Rules:\n"
        "- Each 'prompt' is a clear question a student might ask.\n"
        "- Each 'response' is a 1-2 sentence factual, articulate answer.\n"
        "- Cover different subtopics within the domain.\n"
        "- Vary question phrasing (What, Who, When, Why, How).\n"
        "Output format: [{\"prompt\": \"...\", \"response\": \"...\"}, ...]"
    )
    raw = call_teacher([
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ], max_tokens=3000)

    valid = _parse_json_pairs(raw)
    if valid:
        log.info(f"[TEACHER] Generated {len(valid)} valid pairs.")
    return valid


# ── Generate Remedial Pairs for Failures ─────────────────────────────────────
def generate_remedial_pairs(failures: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Ask the AI Teacher to create focused lessons for failed questions."""
    if not failures:
        return []
    log.info(f"[TEACHER] Generating remedial lessons for {len(failures)} failures...")
    fail_summary = "\n".join([
        f"Q: {f['prompt']}\nKAIN answered: {f['output']}\nExpected keywords: {f['keywords']}"
        for f in failures
    ])
    user_msg = (
        f"My AI model failed these questions. Create targeted remedial Q&A pairs "
        f"that reinforce the correct facts it needs to learn:\n\n{fail_summary}\n\n"
        "Output ONLY a JSON array of {\"prompt\": \"...\", \"response\": \"...\"} pairs."
    )
    raw = call_teacher([
        {"role": "system", "content": "You are an expert AI remedial tutor. Output only valid JSON."},
        {"role": "user", "content": user_msg},
    ], max_tokens=2000)
    return _parse_json_pairs(raw)


# ── Train KAIN on a Batch of Pairs ───────────────────────────────────────────
def train_on_pairs(brain: AutonomousBrain, pairs: List[Dict[str, str]],
                   device, epochs: int = 15, lr: float = 3e-4, batch_size: int = 8) -> float:
    """Run Target-Masked SFT on a batch of Q&A pairs. Returns final loss."""
    if not pairs:
        return 0.0
    model = brain.model.to(device)
    model.train()
    dataset = InstructDataset(brain.tokenizer, pairs, max_seq_len=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * max(1, (len(dataset) + batch_size - 1) // batch_size), eta_min=lr * 0.05
    )
    final_loss = 0.0
    for epoch in range(1, epochs + 1):
        batches = dataset.get_batches(batch_size=batch_size, shuffle=True)
        epoch_loss = 0.0
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
        final_loss = epoch_loss / max(len(batches), 1)
        if epoch % 5 == 0 or epoch == epochs:
            log.info(f"  Epoch {epoch:2d}/{epochs} | Loss: {final_loss:.4f}")
    return final_loss


# ── Benchmark KAIN on a Topic ─────────────────────────────────────────────────
def benchmark_topic(brain: AutonomousBrain, test_pairs: List[Dict[str, str]],
                    device) -> tuple[float, List[Dict]]:
    """Test KAIN on a list of pairs. Returns (pass_rate, failures)."""
    model = brain.model.to(device)
    model.eval()
    passed = 0
    failures = []

    with torch.no_grad():
        for item in test_pairs:
            fmt = f"User: {item['prompt'].strip()}\nKAIN: "
            toks = brain.tokenizer.encode(fmt)
            inp = torch.tensor([toks], dtype=torch.long, device=device)
            gen = []
            for _ in range(60):
                logits, _ = model(inp[:, -512:])
                next_logits = logits[0, -1, :].clone()
                recent = set(inp[0, -15:].tolist())
                for t in recent:
                    next_logits[t] -= 2.0
                probs = F.softmax(next_logits / 0.35, dim=-1)
                v, idxs = torch.topk(probs, min(20, probs.size(-1)))
                probs_filtered = v / v.sum()
                next_tok = idxs[torch.multinomial(probs_filtered, 1)].view(1, 1)
                inp = torch.cat([inp, next_tok], dim=1)
                tok_id = next_tok.item()
                if tok_id == brain.tokenizer.eos_id:
                    break
                gen.append(tok_id)

            output = brain.tokenizer.decode(gen).strip()
            if "User:" in output:
                output = output.split("User:")[0].strip()

            # Check if key facts from the response are present
            expected = item["response"].lower()
            # Extract key content words (>4 chars) from expected answer
            key_words = [w.strip(".,!?;:\"'") for w in expected.split() if len(w) > 4][:5]
            matches = sum(1 for kw in key_words if kw in output.lower())
            is_pass = matches >= max(1, len(key_words) // 2)

            if is_pass:
                passed += 1
            else:
                failures.append({
                    "prompt": item["prompt"],
                    "output": output,
                    "expected": item["response"],
                    "keywords": key_words,
                })

    rate = (passed / max(len(test_pairs), 1)) * 100
    return rate, failures


# ── Main AI Teacher Training Loop ─────────────────────────────────────────────
def run_ai_teacher_loop(
    model_tier: str = "5.5m",
    pairs_per_topic: int = 20,
    train_epochs: int = 15,
    pass_threshold: float = 85.0,
    max_remedial_rounds: int = 3,
    dry_run: bool = False,
    max_topics: Optional[int] = None,
):
    """Full AI-teacher-driven training loop across the curriculum."""
    log.info("=" * 70)
    log.info("KAIN AI TEACHER SYSTEM — Starting")
    log.info(f"Teacher Model : {TEACHER_MODEL}")
    log.info(f"Student Model : {model_tier.upper()}")
    log.info(f"Curriculum    : {len(CURRICULUM)} topics")
    log.info(f"Pass Threshold: {pass_threshold}%")
    log.info("=" * 70)

    # Load KAIN (resuming from latest pointer if matching tier)
    ckpt_path = ROOT / ("kain_100m_checkpoint.pt" if model_tier == "100m" else "kain_instruct_checkpoint.pt")
    latest = load_latest_pointer(ckpt_path)
    if latest.get("tier") == model_tier and latest.get("latest_checkpoint") and Path(latest["latest_checkpoint"]).exists():
        ckpt_path = Path(latest["latest_checkpoint"])
    brain = AutonomousBrain.from_checkpoint(str(ckpt_path))
    device, backend_desc = detect_best_device()
    log.info(f"KAIN loaded: {sum(p.numel() for p in brain.model.parameters())/1e6:.1f}M params on {backend_desc}")

    resume_file = ROOT / "KAIN_STATE" / "teacher_resume.json"
    completed_topics = set()
    if resume_file.exists():
        try:
            completed_topics = set(json.loads(resume_file.read_text(encoding="utf-8")).get("completed_topics", []))
        except Exception:
            pass

    if dry_run:
        pending = [topic for topic in CURRICULUM if topic not in completed_topics]
        log.info(f"[DRY RUN] {len(completed_topics)} topics already done, {len(pending)} pending.")
        for topic in pending[:10]:
            log.info(f"  next: {topic}")
        return

    session_log = []
    import random

    # Load persistent replay pool (core instruct corpus + accumulated AI teacher pairs)
    replay_pool: List[Dict[str, str]] = []
    seen_prompts = set()
    for corpus_file in (ROOT / "data" / "kain_instruct_corpus.json", ROOT / "data" / "ai_teacher_corpus.json"):
        if corpus_file.exists():
            try:
                loaded = json.loads(corpus_file.read_text(encoding="utf-8"))
                for item in loaded:
                    p = item.get("prompt", "").strip()
                    r = item.get("response", "").strip()
                    if p and r and p not in seen_prompts:
                        seen_prompts.add(p)
                        replay_pool.append({"prompt": p, "response": r})
            except Exception as e:
                log.warning(f"Could not load {corpus_file.name}: {e}")
    log.info(f"Loaded {len(replay_pool)} anchor replay pairs to prevent catastrophic forgetting.")

    ai_corpus_path = ROOT / "data" / "ai_teacher_corpus.json"
    ai_corpus_path.parent.mkdir(parents=True, exist_ok=True)
    ai_generated_pairs: List[Dict[str, str]] = []

    processed_topics = 0
    for topic_idx, topic in enumerate(CURRICULUM, 1):
        if max_topics is not None and processed_topics >= max_topics:
            log.info(f"[LIMIT] Reached {max_topics} topic(s) this session; stopping.")
            break
        if topic in completed_topics:
            log.info(f"[RESUME] Skipping already-completed topic {topic_idx}/{len(CURRICULUM)}: {topic}")
            continue
        log.info(f"\n{'='*70}")
        log.info(f"TOPIC {topic_idx}/{len(CURRICULUM)}: {topic}")
        log.info(f"{'='*70}")

        # 1. AI Teacher generates training material
        pairs = generate_training_pairs(topic, count=pairs_per_topic)
        if not pairs:
            log.warning(f"No pairs generated for '{topic}'. Skipping.")
            continue

        # Split: 80% train, 20% test
        split = max(1, int(len(pairs) * 0.8))
        train_pairs = pairs[:split]
        test_pairs = pairs[split:] if pairs[split:] else pairs[:5]

        # 2. Train KAIN with Balanced Experience Replay (prevents forgetting)
        replay_sample = random.sample(replay_pool, min(len(replay_pool), 48)) if replay_pool else []
        mixed_train = train_pairs + replay_sample
        random.shuffle(mixed_train)
        log.info(f"Training on {len(train_pairs)} new pairs + {len(replay_sample)} replay pairs...")
        final_loss = train_on_pairs(brain, mixed_train, device, epochs=train_epochs)
        log.info(f"Initial training complete. Final loss: {final_loss:.4f}")

        # 3. Benchmark
        pass_rate, failures = benchmark_topic(brain, test_pairs, device)
        log.info(f"Benchmark: {pass_rate:.1f}% pass rate ({len(failures)} failures)")

        # 4. Remedial loop
        rounds_used = 0
        for round_num in range(1, max_remedial_rounds + 1):
            if pass_rate >= pass_threshold or not failures:
                break
            rounds_used = round_num
            log.info(f"[REMEDIAL ROUND {round_num}] Requesting targeted lessons for {len(failures)} failures...")
            remedial = generate_remedial_pairs(failures)
            if remedial:
                replay_sample = random.sample(replay_pool, min(len(replay_pool), 32)) if replay_pool else []
                replay = remedial + train_pairs + replay_sample
                random.shuffle(replay)
                loss = train_on_pairs(brain, replay, device, epochs=10, lr=1e-4)
                log.info(f"Remedial training loss: {loss:.4f}")
            pass_rate, failures = benchmark_topic(brain, test_pairs, device)
            log.info(f"After remedial round {round_num}: {pass_rate:.1f}% pass rate")

        # Add newly learned pairs to persistent replay pool & save
        for item in pairs:
            p = item.get("prompt", "").strip()
            r = item.get("response", "").strip()
            if p and r and p not in seen_prompts:
                seen_prompts.add(p)
                entry = {"prompt": p, "response": r}
                replay_pool.append(entry)
                ai_generated_pairs.append(entry)
        ai_corpus_path.write_text(json.dumps(ai_generated_pairs, indent=2, ensure_ascii=False), encoding="utf-8")

        # 5. Save checkpoint & resume state
        brain.save_checkpoint(str(ckpt_path))
        save_latest_pointer(ckpt_path, model_tier, epoch=topic_idx, loss=final_loss, extra={"teacher_topic": topic})
        completed_topics.add(topic)
        processed_topics += 1
        resume_file.write_text(json.dumps({"completed_topics": sorted(completed_topics)}, indent=2), encoding="utf-8")
        log.info(f"Checkpoint saved. Topic '{topic}' complete — {pass_rate:.1f}% pass rate.")

        session_log.append({
            "topic": topic,
            "pairs_trained": len(train_pairs),
            "final_pass_rate": round(pass_rate, 2),
            "remedial_rounds": rounds_used,
        })

        # Brief pause between topics to avoid API rate limits
        time.sleep(2)

    # Final unified consolidation pass across ALL accumulated knowledge
    if replay_pool:
        log.info(f"\n[CONSOLIDATION] Running unified shuffled pass across {len(replay_pool)} total pairs...")
        random.shuffle(replay_pool)
        cons_loss = train_on_pairs(brain, replay_pool, device, epochs=12, lr=1.5e-4)
        brain.save_checkpoint(str(ckpt_path))
        log.info(f"[CONSOLIDATION] Complete (Loss: {cons_loss:.4f}). Final checkpoint saved.")

    # Final summary
    log.info("\n" + "=" * 70)
    log.info("AI TEACHER SESSION COMPLETE")
    log.info("=" * 70)
    for entry in session_log:
        status = "PASSED" if entry["final_pass_rate"] >= pass_threshold else "PARTIAL"
        log.info(f"  [{status}] {entry['topic']}: {entry['final_pass_rate']}% ({entry['pairs_trained']} pairs)")
    log.info("=" * 70)

    summary_path = ROOT / "ai_teacher_session.json"
    summary_path.write_text(json.dumps(session_log, indent=2), encoding="utf-8")
    log.info(f"Session report saved to {summary_path.name}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="5.5m", choices=["5.5m", "100m"])
    parser.add_argument("--pairs", type=int, default=20, help="Q&A pairs per topic")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs per topic")
    parser.add_argument("--threshold", type=float, default=85.0, help="Pass rate threshold %%")
    parser.add_argument("--dry-run", action="store_true", help="Show which topics are still pending, then exit without calling the API")
    parser.add_argument("--limit", type=int, default=None, help="Teach at most this many new topics in this session")
    args = parser.parse_args()

    run_ai_teacher_loop(
        model_tier=args.model,
        pairs_per_topic=args.pairs,
        train_epochs=args.epochs,
        pass_threshold=args.threshold,
        dry_run=args.dry_run,
        max_topics=args.limit,
    )
