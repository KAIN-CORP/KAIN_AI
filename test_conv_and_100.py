import json
import os
import random
import re
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "venv" / "Library" / "bin"
if BIN_DIR.exists():
    os.environ["PATH"] = str(BIN_DIR) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(BIN_DIR))

import torch
import torch.nn.functional as F
from kain_instruct_trainer import KainInstructTrainer
from tokenizer import EOS_ID

BASIC_CONV_CHECKS = [
    ("hi", ["hello", "hi", "help"]),
    ("hello", ["hello", "kain"]),
    ("good morning", ["morning", "help", "day"]),
    ("how are you?", ["well", "doing", "help"]),
    ("who are you?", ["kain", "kavinitin"]),
    ("who created you?", ["kavinitin", "kain corp"]),
    ("what is your name?", ["kain"]),
    ("what is kain corp?", ["kavinitin", "kain"]),
    ("thank you", ["welcome", "help"]),
    ("thanks a lot", ["welcome", "help"]),
    ("bye", ["goodbye", "bye", "day"]),
    ("good night", ["night", "rest"]),
    ("sorry", ["apologize", "fine", "help"]),
    ("i don't understand", ["simpler", "explain", "part"]),
    ("can you help me", ["yes", "help", "together"]),
    ("what can you do?", ["chat", "math", "science", "code", "answer"]),
    ("tell me a joke", ["programmers", "bugs", "dark"]),
    ("tell me a fun fact", ["honey", "spoils", "years"]),
    ("do you have feelings", ["no", "feelings", "ai"]),
    ("what if you don't know something", ["honest", "sure", "know"]),
]


def is_garbled(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return True
    bad_markers = ["t: oumbers", "\nin:", "ouser:", "oassistant:"]
    low = text.lower()
    return any(m in low for m in bad_markers)


def score_match(pred: str, ref: str) -> bool:
    if is_garbled(pred):
        return False
    # Extract meaningful content words (>= 4 chars or numbers) from ref
    ref_tokens = re.findall(r"[a-zA-Z0-9]+", ref.lower())
    keywords = [t for t in ref_tokens if len(t) >= 4 or t.isdigit()]
    if not keywords:
        keywords = ref_tokens
    pred_low = pred.lower()
    hits = sum(1 for kw in set(keywords) if kw in pred_low)
    needed = max(1, min(3, len(set(keywords)) // 3 + 1))
    return hits >= needed


@torch.no_grad()
def generate_reply(trainer: KainInstructTrainer, prompt: str, max_new_tokens: int = 96, temperature: float = 0.1) -> str:
    trainer.model.eval()
    fmt = f"User: {prompt}\nKAIN: "
    toks = trainer.tokenizer.encode(fmt)
    inp = torch.tensor([toks], dtype=torch.long, device=trainer.device)
    gen = []
    for _ in range(max_new_tokens):
        logits, _ = trainer.model(inp[:, -512:])
        next_logits = logits[0, -1, :].clone()
        recent = set(inp[0, -10:].tolist())
        for t in recent:
            next_logits[t] -= 1.0
        if temperature <= 0.05:
            next_id = int(torch.argmax(next_logits).item())
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            v, idxs = torch.topk(probs, min(20, probs.size(-1)))
            choice = torch.multinomial(v / v.sum(), 1)
            next_id = int(idxs[choice].item())
        if next_id == EOS_ID:
            break
        gen.append(next_id)
        next_tok = torch.tensor([[next_id]], dtype=torch.long, device=trainer.device)
        inp = torch.cat([inp, next_tok], dim=1)
    return trainer.tokenizer.decode(gen).strip()


def main():
    trainer = KainInstructTrainer(model_target="100m", auto_resume=True)

    print("=== PART 1: 20 BASIC CONVERSATION CHECKS ===")
    conv_results = []
    conv_pass = 0
    for prompt, expected_any in BASIC_CONV_CHECKS:
        ans = generate_reply(trainer, prompt, max_new_tokens=80, temperature=0.1)
        ok = (not is_garbled(ans)) and any(k in ans.lower() for k in expected_any)
        if ok:
            conv_pass += 1
        conv_results.append({"prompt": prompt, "answer": ans, "pass": ok})
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {prompt} -> {ans}")

    print(f"\nBasic Conversation Score: {conv_pass}/{len(BASIC_CONV_CHECKS)}\n")

    print("=== PART 2: 100 RANDOM QUESTION VERIFICATION ===")
    corpus = json.loads((BASE_DIR / "data" / "kain_perfect_conv_corpus.json").read_text(encoding="utf-8"))
    rng = random.Random(42)
    sample_100 = rng.sample(corpus, min(100, len(corpus)))

    t0 = time.time()
    q_results = []
    q_pass = 0
    for idx, item in enumerate(sample_100, 1):
        p = item["prompt"]
        ref = item["response"]
        ans = generate_reply(trainer, p, max_new_tokens=96, temperature=0.1)
        ok = score_match(ans, ref)
        if ok:
            q_pass += 1
        q_results.append({"id": idx, "prompt": p, "expected": ref, "answer": ans, "pass": ok})
        if idx % 20 == 0:
            print(f"Progress: {idx}/100 | Passed so far: {q_pass}/{idx}")

    elapsed = time.time() - t0
    out = {
        "basic_conversation_pass": conv_pass,
        "basic_conversation_total": len(BASIC_CONV_CHECKS),
        "basic_conversation_results": conv_results,
        "random_100_pass": q_pass,
        "random_100_total": len(sample_100),
        "elapsed_seconds": round(elapsed, 2),
        "random_100_results": q_results,
    }
    out_path = BASE_DIR / "conv_100_test_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n100-Question Score: {q_pass}/{len(sample_100)} in {elapsed:.1f}s")
    print(f"Saved full results to {out_path}")


if __name__ == "__main__":
    main()
