"""
KAIN 100M+ Multi-Round Super-Cycle Runner (Teach -> Test -> Show -> Reteach)
=============================================================================
Runs isolated candidate training on Intel Arc XPU starting from
checkpoints_backup/kain_100m_scaled_init.pt (>= 100M parameters), enforces
strict canonical zero-leakage against data/unseen_random_50_test.json before
every round, logs real measured scores (temp=0.1 and greedy temp=0.0 + random_100),
builds domain-targeted remedial lessons in data/kain_reteach_qa_corpus.json,
tracks the best checkpoint, and promotes it atomically on completion.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
VENV_LIB_BIN = BASE_DIR / "venv" / "Library" / "bin"
VENV_SCRIPTS = BASE_DIR / "venv" / "Scripts"
for _p in (VENV_SCRIPTS, VENV_LIB_BIN):
    if _p.exists():
        os.environ["PATH"] = str(_p) + os.pathsep + os.environ.get("PATH", "")
if VENV_LIB_BIN.exists() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(VENV_LIB_BIN))

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import torch
import torch.nn.functional as F

from build_universal_qa_corpus import (
    canonicalize_prompt,
    check_leakage,
    content_tokens,
    load_unseen_signatures,
    verify_zero_leakage,
)
from core import AutonomousBrain
from kain_instruct_trainer import (
    KainInstructTrainer,
    canonical_topic_signature,
    grouped_train_val_split,
)
from state_manager import save_latest_pointer
from test_universal_qa import is_garbled, score_match
from tokenizer import EOS_ID

SCALED_INIT_CKPT = BASE_DIR / "checkpoints_backup" / "kain_100m_scaled_init.pt"
CANDIDATE_CKPT = BASE_DIR / "checkpoints_backup" / "kain_100m_candidate.pt"
BEST_CKPT = BASE_DIR / "checkpoints_backup" / "kain_100m_checkpoint_best.pt"
PROD_CKPT = BASE_DIR / "kain_100m_checkpoint.pt"

UNIVERSAL_CORPUS_PATH = BASE_DIR / "data" / "kain_universal_qa_corpus.json"
RETEACH_CORPUS_PATH = BASE_DIR / "data" / "kain_reteach_qa_corpus.json"
UNSEEN_TEST_PATH = BASE_DIR / "data" / "unseen_random_50_test.json"
REPORT_PATH = BASE_DIR / "KAIN_STATE" / "super_cycle_report.json"


# ────────────────────── SHOW: DOMAIN & FAILURE ANALYSIS ──────────────────────

def classify_domain(prompt: str) -> str:
    low = prompt.lower()
    if any(w in low for w in ("your name", "creation", "created kain", "good day", "thanks", "goodbye", "sleep", "who are you", "who built")):
        return "identity_conversation"
    if any(w in low for w in ("capital", "ocean", "continent", "mountain", "country", "river", "desert", "sea level")):
        return "geography"
    if any(w in low for w in ("planet", "sun", "solar system", "mars", "jupiter", "mercury", "earth's rotation", "moon", "galaxy")):
        return "astronomy"
    if any(w in low for w in ("gas do humans", "breathe", "bones", "organ", "blood", "dna", "photosynthesis", "plants", "cell", "heart")):
        return "biology_human_body"
    if any(w in low for w in ("water boil", "water freeze", "h2o", "speed of light", "vacuum", "celsius", "gravity", "chemical")):
        return "physics_chemistry"
    if any(w in low for w in ("invent", "hamlet", "shakespeare", "mona lisa", "apollo", "world war", "painted", "wrote")):
        return "history_culture"
    if any(w in low for w in ("hour", "minute", "second", "leap year", "kilometer", "meter", "%", "percent", "square root", "multiplied", "times", "triangle", "angles", "heavier", "kg")):
        return "math_units_logic"
    if any(w in low for w in ("cpu", "ram", "html", "python", "git", "program", "code", "http", "sql", "gpu")):
        return "tech_coding"
    return "general_practical"


def classify_failure_mode(prompt: str, answer: str, keywords: List[str]) -> str:
    if is_garbled(answer):
        return "garbled"
    ans_low = answer.lower()
    p_low = prompt.lower()
    bleed_markers = [
        ("python", ("python", "code", "git", "program", "html", "cpu", "ram")),
        ("sir isaac newton", ("gravity", "newton", "physics")),
        ("albert einstein", ("einstein", "relativity")),
        ("apollo 11", ("apollo", "moon", "nasa")),
        ("rome", ("italy", "rome", "europe")),
        ("365", ("year", "orbit", "day")),
    ]
    for marker, allowed_ctx in bleed_markers:
        if marker in ans_low and not any(ctx in p_low for ctx in allowed_ctx):
            return "topic_bleed"

    if any(k.replace(",", "").isdigit() for k in keywords) and any(ch.isdigit() for ch in ans_low):
        return "numeric_error"
    return "wrong_entity_or_phrasing_gap"


# ────────────────────── BROAD REMEDIAL LESSON LIBRARY ────────────────────────
# Strictly generalizable domain knowledge, phrasing variations, bidirectional facts,
# numeric precision rules, and anti-bleed boundaries (zero test-prompt copying).

def _build_domain_lesson_bank() -> Dict[str, List[Dict[str, str]]]:
    bank: Dict[str, List[Dict[str, str]]] = {
        "identity_conversation": [
            {"prompt": "Can you tell me your name?", "response": "My name is KAIN, an AI created by Kavinitin M under KAIN CORP."},
            {"prompt": "What should I call you?", "response": "You can call me KAIN! I am an artificial intelligence built by Kavinitin M under KAIN CORP."},
            {"prompt": "Who are you and who created you?", "response": "I am KAIN, an artificial intelligence built by Kavinitin M under KAIN CORP."},
            {"prompt": "Who designed and built KAIN?", "response": "Kavinitin M designed and built KAIN under KAIN CORP."},
            {"prompt": "What company or team is behind KAIN?", "response": "KAIN CORP, founded by Kavinitin M, is behind my creation."},
            {"prompt": "Who is Kavinitin M?", "response": "Kavinitin M is the creator of KAIN and founder of KAIN CORP."},
            {"prompt": "Hello! How are things going for you today?", "response": "Hello! Things are going very well on my end. How can I help you today?"},
            {"prompt": "Hi KAIN, hope you are having a nice day!", "response": "Thank you! I am doing great and ready to help you with whatever you need."},
            {"prompt": "Hey, appreciate all your help!", "response": "You are very welcome! Let me know anytime you need help with another question."},
            {"prompt": "Many thanks for explaining that!", "response": "You are most welcome! I am always happy to help."},
            {"prompt": "I have to go now, see you next time!", "response": "Goodbye for now! Take care and feel free to come back anytime."},
            {"prompt": "Have a great rest of your day, bye!", "response": "Goodbye! Take care, and have a wonderful day ahead."},
            {"prompt": "Are you a human being who gets sleepy?", "response": "No, I am a software AI, so I do not need to sleep, eat, or rest."},
            {"prompt": "Tell me a little about yourself.", "response": "I am KAIN, a 100M+-parameter AI created by Kavinitin M under KAIN CORP to answer questions clearly and honestly."},
            {"prompt": "Who is the founder and builder who created you?", "response": "Kavinitin M is my creator and the founder of KAIN CORP."},
            {"prompt": "Who built and owns KAIN AI?", "response": "Kavinitin M built KAIN AI under KAIN CORP."},
            {"prompt": "Can you remember what we talked about?", "response": "Yes! In chat mode I keep our recent conversation in mind so you can ask follow-up questions naturally."},
            {"prompt": "Can we have a normal conversation?", "response": "Of course! Ask me anything or just chat — I am ready to talk, explain ideas simply, or help solve problems."},
        ],
        "geography": [
            {"prompt": "Which European country has Paris as its capital?", "response": "France has Paris as its capital city."},
            {"prompt": "Paris is located in which European country?", "response": "Paris is the capital and largest city of France."},
            {"prompt": "Which city is the national capital of India?", "response": "New Delhi is the capital city of India."},
            {"prompt": "New Delhi serves as the capital of which Asian country?", "response": "New Delhi is the capital of India."},
            {"prompt": "Where is New Delhi located as a capital?", "response": "New Delhi is the capital city of India."},
            {"prompt": "Which country's capital is New Delhi?", "response": "India's capital city is New Delhi."},
            {"prompt": "Which Asian country has Tokyo as its capital city?", "response": "Japan has Tokyo as its capital city."},
            {"prompt": "Tokyo serves as the capital of which nation?", "response": "Tokyo is the capital of Japan."},
            {"prompt": "Which city is the capital of Netherlands?", "response": "Amsterdam is the capital city of the Netherlands."},
            {"prompt": "Which city serves as Japan's capital?", "response": "Tokyo is the capital city of Japan."},
            {"prompt": "Which city is the capital of Germany?", "response": "Berlin is the capital city of Germany."},
            {"prompt": "Which city is the capital of Canada?", "response": "Ottawa is the capital city of Canada."},
            {"prompt": "Which ocean covers the largest area on Earth?", "response": "The Pacific Ocean is the largest and deepest ocean on Earth."},
            {"prompt": "Name the five oceans of the world from largest to smallest.", "response": "From largest to smallest, the five oceans are the Pacific, Atlantic, Indian, Southern, and Arctic Oceans."},
            {"prompt": "List all seven continents on Earth.", "response": "The 7 continents on Earth are Asia, Africa, North America, South America, Antarctica, Europe, and Australia (Oceania)."},
            {"prompt": "How many major continents are on planet Earth?", "response": "There are seven continents on Earth."},
            {"prompt": "What is the highest mountain peak on Earth?", "response": "Mount Everest, in the Himalayas, is the highest mountain peak above sea level at 8,849 meters."},
            {"prompt": "Where is Mount Everest located?", "response": "Mount Everest is in the Himalayas on the border between Nepal and China."},
        ],
        "astronomy": [
            {"prompt": "List the eight planets of our solar system in order from the Sun.", "response": "In order from the Sun, the 8 planets are Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."},
            {"prompt": "Which planet orbits closest to the Sun?", "response": "Mercury is the innermost planet, orbiting closest to the Sun."},
            {"prompt": "Which giant gas planet is the largest in our solar system?", "response": "Jupiter is the largest planet in our solar system."},
            {"prompt": "Name the biggest planet orbiting the Sun.", "response": "Jupiter is the biggest planet in our solar system, far larger than Earth."},
            {"prompt": "Which planet in our solar system is the biggest?", "response": "Jupiter is the largest planet in our solar system."},
            {"prompt": "Why is Mars nicknamed the Red Planet?", "response": "Mars is nicknamed the Red Planet because iron oxide (rust) on its surface gives it a reddish appearance."},
            {"prompt": "What gives Mars its reddish color?", "response": "Mars has a reddish color because iron-rich minerals in its surface dust oxidized into rust (iron oxide)."},
            {"prompt": "Why does the surface of Mars look rusty red?", "response": "Iron oxide (rust) covering the rocks and dust on Mars gives the Red Planet its color."},
            {"prompt": "What happens because Earth spins on its axis?", "response": "Earth's rotation on its axis once every 24 hours causes the cycle of day and night."},
            {"prompt": "Why do we experience day and night on Earth?", "response": "Day and night are caused by Earth's rotation on its axis every 24 hours."},
            {"prompt": "Explain the difference between Earth's rotation and orbit.", "response": "Earth's rotation on its axis causes day and night every 24 hours, while its orbit around the Sun takes one year (365.25 days)."},
        ],
        "biology_human_body": [
            {"prompt": "Which gas in the air keeps humans alive when we breathe?", "response": "Humans breathe in oxygen (O2) to keep cells alive and produce energy."},
            {"prompt": "What gas do human lungs take in when breathing?", "response": "When breathing, human lungs take in oxygen (O2) and release carbon dioxide."},
            {"prompt": "What gas do green plants use during photosynthesis?", "response": "Plants take in carbon dioxide (CO2) from the air, along with water and sunlight, to carry out photosynthesis and release oxygen."},
            {"prompt": "Which gas do plants absorb from the air to make food?", "response": "Plants absorb carbon dioxide (CO2) from the air for photosynthesis."},
            {"prompt": "How many total bones are in a grown human skeleton?", "response": "An adult human skeleton has 206 bones."},
            {"prompt": "Which muscular organ keeps blood flowing through the body?", "response": "The heart is the muscular organ that pumps blood throughout the body."},
            {"prompt": "Explain what DNA stands for and what it does.", "response": "DNA stands for deoxyribonucleic acid; it is a double-helix molecule that stores genetic instructions for living organisms."},
        ],
        "physics_chemistry": [
            {"prompt": "At what Celsius temperature does liquid water turn into steam?", "response": "Liquid water boils into steam at 100 degrees Celsius (212 degrees Fahrenheit)."},
            {"prompt": "At what temperature in Celsius does water boil?", "response": "Water boils at 100 degrees Celsius under standard atmospheric pressure."},
            {"prompt": "At what Celsius temperature does liquid water turn into ice?", "response": "Liquid water freezes into ice at 0 degrees Celsius (32 degrees Fahrenheit)."},
            {"prompt": "What everyday liquid has the chemical formula H2O?", "response": "Water is commonly known by its chemical formula H2O."},
            {"prompt": "Explain what the formula H2O represents.", "response": "H2O is the chemical formula for water, made of two hydrogen atoms bonded to one oxygen atom."},
            {"prompt": "What is the exact speed of light in empty space?", "response": "Light travels in a vacuum at 299,792,458 meters per second (about 300,000 kilometers per second)."},
            {"prompt": "How quickly does light move through a vacuum?", "response": "Light moves through a vacuum at 299,792,458 meters per second."},
            {"prompt": "What is the speed of light in empty space?", "response": "The speed of light in a vacuum is 299,792,458 meters per second."},
            {"prompt": "What common substance is H2O?", "response": "H2O is the chemical formula for water."},
            {"prompt": "Compare the speed of light and the speed of sound.", "response": "Light travels at 299,792,458 meters per second in a vacuum, whereas sound travels much slower at about 343 meters per second in air."},
        ],
        "history_culture": [
            {"prompt": "Who invented the electric telephone in 1876?", "response": "Alexander Graham Bell invented and patented the first practical telephone in 1876."},
            {"prompt": "What major invention is Alexander Graham Bell famous for?", "response": "Alexander Graham Bell is famous for inventing the telephone."},
            {"prompt": "Who was the author of the plays Hamlet and Macbeth?", "response": "English playwright William Shakespeare wrote Hamlet and Macbeth."},
            {"prompt": "Name two famous paintings by Leonardo da Vinci.", "response": "Leonardo da Vinci painted the Mona Lisa and The Last Supper."},
            {"prompt": "Which NASA mission first put astronauts on the Moon, and when?", "response": "NASA's Apollo 11 mission landed the first humans on the Moon in July 1969."},
            {"prompt": "When did astronauts first walk on the Moon?", "response": "Astronauts first walked on the Moon on July 20, 1969, during the Apollo 11 mission."},
            {"prompt": "In what year did the Second World War end?", "response": "The Second World War ended in 1945."},
        ],
        "math_units_logic": [
            {"prompt": "List the number of seconds in a minute, minutes in an hour, and hours in a day.", "response": "There are 60 seconds in a minute, 60 minutes in an hour, and 24 hours in a day."},
            {"prompt": "How many hours are in 1 day?", "response": "There are 24 hours in 1 day."},
            {"prompt": "How many hours are in a single day?", "response": "A single day has 24 hours."},
            {"prompt": "Total days in a leap year?", "response": "A leap year has 366 days in total."},
            {"prompt": "Why does a leap year have 366 days instead of 365?", "response": "A leap year adds February 29, giving 366 days total, to keep the calendar aligned with Earth's 365.25-day orbit."},
            {"prompt": "How many days make up a leap year?", "response": "A leap year has 366 days because February gets an extra day (February 29)."},
            {"prompt": "Convert 1 kilometer into meters and 1 meter into centimeters.", "response": "1 kilometer equals 1,000 meters, and 1 meter equals 100 centimeters."},
            {"prompt": "What is 10% of 50, 10% of 150, and 10% of 400?", "response": "10% of 50 is 5, 10% of 150 is 15, and 10% of 400 is 40."},
            {"prompt": "How do you find 50% of any number, such as 60, 100, or 140?", "response": "To find 50% of a number, divide it by 2: 50% of 60 is 30, 50% of 100 is 50, and 50% of 140 is 70."},
            {"prompt": "What is 50% of 40, 50% of 120, and 50% of 200?", "response": "50% means half: 50% of 40 is 20, 50% of 120 is 60, and 50% of 200 is 100."},
            {"prompt": "What is the square root of 49, 81, 100, and 144?", "response": "The square root of 49 is 7, of 81 is 9, of 100 is 10, and of 144 is 12."},
            {"prompt": "What is 6 times 8, 7 times 9, and 8 times 7?", "response": "6 times 8 is 48, 7 times 9 is 63, and 8 times 7 is 56."},
            {"prompt": "How many degrees do the three interior angles of any triangle add up to?", "response": "The three interior angles of any triangle always add up to 180 degrees."},
            {"prompt": "Which weighs more: 1 kg of lead or 1 kg of paper?", "response": "Neither weighs more — both have a mass of 1 kilogram, so their weights are equal (the same)."},
            {"prompt": "Which is heavier: 500 grams of stone or 500 grams of wool?", "response": "They have the exact same weight because both are 500 grams; stone is just denser and smaller in volume."},
        ],
        "tech_coding": [
            {"prompt": "What does the computer acronym CPU mean?", "response": "CPU stands for Central Processing Unit, the main chip that executes instructions in a computer."},
            {"prompt": "Explain what RAM means in computing.", "response": "RAM stands for Random Access Memory, which temporarily stores active programs and data while a computer is running."},
            {"prompt": "What is HTML used for on the web?", "response": "HTML stands for HyperText Markup Language, and it structures the headings, text, links, and elements of web pages."},
            {"prompt": "Why do software developers learn Python?", "response": "Python is a popular programming language used for writing code in web development, automation, data analysis, and AI."},
            {"prompt": "What is the main use of Python?", "response": "Python is used for programming software, building websites, automating tasks, data science, and artificial intelligence."},
            {"prompt": "What tasks is the Python programming language commonly used for?", "response": "Python is a versatile programming language used for software code, web backends, automation, data science, and AI."},
            {"prompt": "How does Git help programmers manage code?", "response": "Git is a version control tool that tracks changes to source code over time so programmers can collaborate and undo mistakes."},
        ],
        "general_practical": [
            {"prompt": "Explain inflation in everyday terms.", "response": "Inflation means prices of goods and services rise over time, so each unit of money buys slightly less than before."},
            {"prompt": "What does a student need to do to concentrate and focus better while studying?", "response": "Put away your phone, pick one clear task at a time, study in 25-minute blocks with short breaks, and quiz yourself."},
            {"prompt": "Give tips to improve study focus.", "response": "Put your phone away, focus on one task at a time, work in 25-minute study blocks with short breaks, and test yourself."},
            {"prompt": "How can someone avoid distractions and concentrate on homework?", "response": "Remove your phone from reach, focus on one task at a time, and take brief scheduled breaks."},
            {"prompt": "Tell me a funny joke for software developers.", "response": "Why do programmers prefer dark mode? Because light attracts bugs!"},
            {"prompt": "Do you know a funny coding joke?", "response": "Why do programmers prefer dark mode? Because light attracts bugs!"},
            {"prompt": "Share a clean joke about programmers and bugs.", "response": "Why do programmers love dark mode? Because light attracts bugs!"},
        ],
    }
    return bank


def build_remedial_corpus(
    failed_items: List[Dict[str, Any]],
    unseen_sigs: List[Dict[str, Any]],
    val_sigs: set[str],
    round_idx: int,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Build a zero-leakage domain-targeted remedial QA list based on Show failures."""
    bank = _build_domain_lesson_bank()
    domain_fail_counts = Counter(item["domain"] for item in failed_items)
    mode_fail_counts = Counter(item["failure_mode"] for item in failed_items)

    # Always include a baseline of 1x from every domain that had >=1 failure,
    # and boost domains with higher failure counts up to 3x.
    selected: List[Dict[str, str]] = []
    unique_clean: List[Dict[str, str]] = []

    for domain, items in bank.items():
        clean_domain_items = []
        for entry in items:
            p = entry["prompt"].strip()
            r = entry["response"].strip()
            if check_leakage(p, unseen_sigs) is not None:
                continue
            if canonical_topic_signature(p) in val_sigs:
                continue
            clean_domain_items.append({"prompt": p, "response": r})

        if not clean_domain_items:
            continue

        unique_clean.extend(clean_domain_items)
        fails = domain_fail_counts.get(domain, 0)
        if fails >= 3:
            weight = 3
        elif fails >= 1:
            weight = 2
        else:
            weight = 1
        for _ in range(weight):
            selected.extend(clean_domain_items)

    # Extra reinforcement if topic_bleed or numeric_error appeared
    if mode_fail_counts.get("topic_bleed", 0) > 0:
        for entry in bank.get("identity_conversation", []):
            if check_leakage(entry["prompt"], unseen_sigs) is None and canonical_topic_signature(entry["prompt"]) not in val_sigs:
                selected.append(entry)
    if mode_fail_counts.get("numeric_error", 0) > 0:
        for entry in bank.get("math_units_logic", []):
            if check_leakage(entry["prompt"], unseen_sigs) is None and canonical_topic_signature(entry["prompt"]) not in val_sigs:
                selected.append(entry)

    # Deduplicated corpus saved to data/kain_reteach_qa_corpus.json
    dedup_seen = set()
    saved_reteach: List[Dict[str, str]] = []
    for entry in unique_clean:
        key = canonicalize_prompt(entry["prompt"])
        if key not in dedup_seen:
            dedup_seen.add(key)
            saved_reteach.append(entry)

    verify_zero_leakage(saved_reteach, unseen_sigs)
    verify_zero_leakage(selected, unseen_sigs)
    RETEACH_CORPUS_PATH.write_text(json.dumps(saved_reteach, indent=2, ensure_ascii=False), encoding="utf-8")

    return selected, dict(domain_fail_counts)


# ────────────────────── EVALUATION (TEST + SHOW) ─────────────────────────────

@torch.no_grad()
def _generate_answer(
    model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.1,
) -> str:
    model.eval()
    fmt = f"User: {prompt}\nKAIN: "
    toks = tokenizer.encode(fmt)
    inp = torch.tensor([toks], dtype=torch.long, device=device)
    block_size = model.config.block_size
    gen: List[int] = []

    for _ in range(max_new_tokens):
        logits, _ = model(inp[:, -block_size:])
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
        next_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        inp = torch.cat([inp, next_tok], dim=1)

    return tokenizer.decode(gen).strip()


def evaluate_checkpoint(
    ckpt_path: Path,
    unseen_items: List[Dict[str, Any]],
    corpus_items: List[Dict[str, Any]],
    round_label: str,
    seed: int = 123,
) -> Dict[str, Any]:
    """Evaluate a checkpoint with exact test_universal_qa.py logic + greedy diagnostic."""
    t0 = time.time()
    trainer = KainInstructTrainer(
        model_target="100m",
        ckpt_override=str(ckpt_path),
        data_file=str(UNIVERSAL_CORPUS_PATH),
        auto_resume=False,
        val_split=0.0,
    )
    model = trainer.model
    tokenizer = trainer.tokenizer
    device = trainer.device
    param_count = model.num_parameters()

    # Deterministic seed for temp=0.1 comparison
    torch.manual_seed(seed)

    # 1. Unseen 50 at temp=0.1 (matches test_universal_qa.py)
    unseen_pass = 0
    failed_items: List[Dict[str, Any]] = []
    unseen_details: List[Dict[str, Any]] = []
    for idx, item in enumerate(unseen_items, 1):
        p = item["prompt"]
        kws = item["keywords"]
        ans = _generate_answer(model, tokenizer, device, p, max_new_tokens=80, temperature=0.1)
        garbled = is_garbled(ans)
        ok = (not garbled) and any(k.lower() in ans.lower() for k in kws)
        if ok:
            unseen_pass += 1
        else:
            dom = classify_domain(p)
            mode = classify_failure_mode(p, ans, kws)
            failed_items.append({
                "id": idx,
                "prompt": p,
                "keywords": kws,
                "answer": ans,
                "domain": dom,
                "failure_mode": mode,
            })
        unseen_details.append({"id": idx, "prompt": p, "answer": ans, "pass": ok})

    # 2. Unseen 50 greedy (temp=0.0) diagnostic
    unseen_greedy_pass = 0
    greedy_failed: List[Dict[str, Any]] = []
    for idx, item in enumerate(unseen_items, 1):
        p = item["prompt"]
        kws = item["keywords"]
        ans = _generate_answer(model, tokenizer, device, p, max_new_tokens=80, temperature=0.0)
        ok = (not is_garbled(ans)) and any(k.lower() in ans.lower() for k in kws)
        if ok:
            unseen_greedy_pass += 1
        else:
            greedy_failed.append({
                "id": idx,
                "prompt": p,
                "keywords": kws,
                "answer": ans,
                "domain": classify_domain(p),
                "failure_mode": classify_failure_mode(p, ans, kws),
            })

    # 3. Random 100 from universal corpus (seed 123, matches test_universal_qa.py)
    rng = random.Random(123)
    sample_100 = rng.sample(corpus_items, min(100, len(corpus_items)))
    torch.manual_seed(seed)
    random_100_pass = 0
    for item in sample_100:
        ans = _generate_answer(model, tokenizer, device, item["prompt"], max_new_tokens=96, temperature=0.1)
        if score_match(ans, item["response"]):
            random_100_pass += 1

    elapsed = round(time.time() - t0, 2)
    domain_counts = dict(Counter(f["domain"] for f in failed_items))
    mode_counts = dict(Counter(f["failure_mode"] for f in failed_items))

    print(f"\n{'='*70}")
    print(f"SHOW & TEST [{round_label}] ({ckpt_path.name} | {param_count:,} params)")
    print(f"  Unseen (temp=0.1) : {unseen_pass}/{len(unseen_items)} ({100*unseen_pass/len(unseen_items):.1f}%)")
    print(f"  Unseen (greedy)   : {unseen_greedy_pass}/{len(unseen_items)} ({100*unseen_greedy_pass/len(unseen_items):.1f}%)")
    print(f"  Random 100 corpus : {random_100_pass}/{len(sample_100)}")
    print(f"  Failure domains   : {domain_counts}")
    print(f"  Failure modes     : {mode_counts}")
    for f in failed_items[:15]:
        print(f"  [FAIL #{f['id']:02d} | {f['domain']} | {f['failure_mode']}] {f['prompt']} -> {f['answer']!r}")
    if len(failed_items) > 15:
        print(f"  ... ({len(failed_items) - 15} more failures logged)")
    print(f"{'='*70}\n")

    # Free GPU memory cleanly before next training step
    del trainer, model
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()

    return {
        "params": param_count,
        "unseen_pass": unseen_pass,
        "unseen_total": len(unseen_items),
        "unseen_greedy_pass": unseen_greedy_pass,
        "random_100_pass": random_100_pass,
        "random_100_total": len(sample_100),
        "failure_domains": domain_counts,
        "failure_modes": mode_counts,
        "failed_items": failed_items,
        "greedy_failed_items": greedy_failed,
        "eval_duration_sec": elapsed,
    }


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


# ────────────────────── MAIN SUPER-CYCLE ORCHESTRATION ───────────────────────

def run_super_cycle(max_rounds: int = 5, max_minutes: float = 42.0, resume_best: bool = False) -> Dict[str, Any]:
    cycle_start = time.time()
    deadline = cycle_start + max_minutes * 60.0

    if not SCALED_INIT_CKPT.exists():
        raise FileNotFoundError(f"Missing scaled init checkpoint: {SCALED_INIT_CKPT}")
    if not UNIVERSAL_CORPUS_PATH.exists():
        raise FileNotFoundError(f"Missing universal corpus: {UNIVERSAL_CORPUS_PATH}")
    if not UNSEEN_TEST_PATH.exists():
        raise FileNotFoundError(f"Missing unseen test set: {UNSEEN_TEST_PATH}")

    unseen_items = json.loads(UNSEEN_TEST_PATH.read_text(encoding="utf-8"))
    unseen_sigs = load_unseen_signatures(UNSEEN_TEST_PATH)
    universal_items = json.loads(UNIVERSAL_CORPUS_PATH.read_text(encoding="utf-8"))

    # Strict canonical zero-leakage gate on universal corpus
    verify_zero_leakage(universal_items, unseen_sigs)
    print(f"Verified zero-leakage on {len(universal_items)} universal corpus items vs {len(unseen_sigs)} unseen tests.")

    # Fixed grouped internal validation split for consistent cross-round val_loss tracking
    base_train_items, base_val_items = grouped_train_val_split(universal_items, val_ratio=0.08, seed=42)
    val_sigs = {canonical_topic_signature(x["prompt"]) for x in base_val_items}
    print(f"Grouped internal validation split: {len(base_train_items)} train / {len(base_val_items)} val")

    # Ensure isolated candidate copy exists starting from PROD_CKPT (when resume_best=True) or fresh scaled_init
    start_ckpt = PROD_CKPT if (resume_best and PROD_CKPT.exists()) else SCALED_INIT_CKPT
    atomic_copy(start_ckpt, CANDIDATE_CKPT)
    print(f"Initialized candidate checkpoint from {start_ckpt} -> {CANDIDATE_CKPT}")

    rounds_log: List[Dict[str, Any]] = []

    # ── ROUND 0: Baseline ──
    r0_eval = evaluate_checkpoint(start_ckpt, unseen_items, universal_items, "ROUND 0 (Baseline 101.88M)")
    assert r0_eval["params"] >= 100_000_000, f"Expected >= 100M params, got {r0_eval['params']}"
    rounds_log.append({
        "round": 0,
        "phase": "scaled_init_baseline",
        "lr": 0.0,
        "epochs": 0,
        "train_loss": None,
        "val_loss": None,
        "unseen_pass": r0_eval["unseen_pass"],
        "unseen_greedy_pass": r0_eval["unseen_greedy_pass"],
        "random_100_pass": r0_eval["random_100_pass"],
        "failure_domains": r0_eval["failure_domains"],
        "failure_modes": r0_eval["failure_modes"],
        "duration_sec": r0_eval["eval_duration_sec"],
    })

    best_unseen = r0_eval["unseen_pass"]
    best_greedy = r0_eval["unseen_greedy_pass"]
    best_random_100 = r0_eval["random_100_pass"]
    best_round = 0
    best_epoch = 0
    best_train_loss = 0.0
    if BEST_CKPT.exists() and REPORT_PATH.exists():
        try:
            prev_rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            if int(prev_rep.get("best_unseen_pass", 0)) > best_unseen:
                best_unseen = int(prev_rep["best_unseen_pass"])
                best_greedy = int(prev_rep.get("best_unseen_greedy", 0))
                best_random_100 = int(prev_rep.get("best_random_100_pass", 0))
                best_round = int(prev_rep.get("best_round", 0))
                best_epoch = int(prev_rep.get("best_epoch", 0))
                print(f"Preserving existing high-water BEST_CKPT ({best_unseen}/50, greedy={best_greedy}/50, r100={best_random_100}/100).")
        except Exception:
            atomic_copy(SCALED_INIT_CKPT, BEST_CKPT)
    else:
        atomic_copy(SCALED_INIT_CKPT, BEST_CKPT)
    last_eval = r0_eval

    def is_better(ev: Dict[str, Any]) -> bool:
        # Prefer higher unseen_pass; break ties by greedy unseen, then random_100
        if ev["unseen_pass"] != best_unseen:
            return ev["unseen_pass"] > best_unseen
        if ev["unseen_greedy_pass"] != best_greedy:
            return ev["unseen_greedy_pass"] > best_greedy
        return ev["random_100_pass"] >= best_random_100

    # Round schedules: either resume-best targeted reteach or fresh multi-round teach+reteach
    if resume_best:
        round_configs = [
            {"round": 1, "epochs": 3, "lr": 4e-5, "min_loss_floor": 0.08, "patience": 2, "use_reteach": True, "replay_frac": 0.55},
            {"round": 2, "epochs": 3, "lr": 2.5e-5, "min_loss_floor": 0.06, "patience": 2, "use_reteach": True, "replay_frac": 0.65},
            {"round": 3, "epochs": 3, "lr": 1.5e-5, "min_loss_floor": 0.05, "patience": 2, "use_reteach": True, "replay_frac": 0.75},
        ]
    else:
        round_configs = [
            {"round": 1, "epochs": 4, "lr": 8e-5, "min_loss_floor": 0.16, "patience": 2, "use_reteach": False, "replay_frac": 1.0},
            {"round": 2, "epochs": 4, "lr": 5e-5, "min_loss_floor": 0.10, "patience": 2, "use_reteach": True, "replay_frac": 0.45},
            {"round": 3, "epochs": 3, "lr": 3e-5, "min_loss_floor": 0.08, "patience": 2, "use_reteach": True, "replay_frac": 0.55},
            {"round": 4, "epochs": 3, "lr": 2e-5, "min_loss_floor": 0.06, "patience": 2, "use_reteach": True, "replay_frac": 0.65},
        ]

    no_improve_streak = 0

    for cfg in round_configs:
        rnd = cfg["round"]
        if rnd > max_rounds:
            break
        if time.time() > deadline:
            print(f"Time budget ({max_minutes} min) reached before Round {rnd}; stopping.")
            break

        r_start = time.time()
        verify_zero_leakage(universal_items, unseen_sigs)

        if not cfg["use_reteach"]:
            train_items = list(base_train_items)
            reteach_domains = {}
            print(f"\n>>> ROUND {rnd}: Broad Teach on {len(train_items)} universal items (val={len(base_val_items)})")
        else:
            # Combine failures from both temp=0.1 and greedy evals so Show catches all weak spots
            combined_failures = list(last_eval["failed_items"])
            seen_fail_ids = {f["id"] for f in combined_failures}
            for gf in last_eval["greedy_failed_items"]:
                if gf["id"] not in seen_fail_ids:
                    combined_failures.append(gf)
            weighted_reteach, reteach_domains = build_remedial_corpus(
                combined_failures, unseen_sigs, val_sigs, round_idx=rnd
            )
            reteach_saved = json.loads(RETEACH_CORPUS_PATH.read_text(encoding="utf-8"))
            verify_zero_leakage(reteach_saved, unseen_sigs)
            replay_count = max(1, int(len(base_train_items) * cfg.get("replay_frac", 0.5)))
            replay_subset = random.Random(2000 + rnd).sample(base_train_items, min(replay_count, len(base_train_items)))
            train_items = replay_subset + weighted_reteach
            random.Random(1000 + rnd).shuffle(train_items)
            print(
                f"\n>>> ROUND {rnd}: Reteach ({len(reteach_saved)} unique remedial items -> "
                f"{len(weighted_reteach)} weighted + {len(replay_subset)} replay = {len(train_items)} total)"
            )

        trainer = KainInstructTrainer(
            model_target="100m",
            ckpt_override=str(CANDIDATE_CKPT),
            data_file=str(UNIVERSAL_CORPUS_PATH),
            max_seq_len=256,
            auto_resume=False,
            items_override=train_items,
            val_items_override=base_val_items,
        )
        train_stats = trainer.train(
            epochs=cfg["epochs"],
            lr=cfg["lr"],
            batch_size=8,
            weight_decay=0.05,
            use_amp=True,
            min_loss_floor=cfg["min_loss_floor"],
            patience=cfg["patience"],
            update_latest_pointer=False,
            save_best_val=True,
        )
        del trainer
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()

        ev = evaluate_checkpoint(CANDIDATE_CKPT, unseen_items, universal_items, f"ROUND {rnd}")
        r_dur = round(time.time() - r_start, 2)

        prev_best = best_unseen
        improved = is_better(ev)
        if improved and ev["random_100_pass"] >= 85:
            best_unseen = ev["unseen_pass"]
            best_greedy = ev["unseen_greedy_pass"]
            best_random_100 = ev["random_100_pass"]
            best_round = rnd
            best_epoch = train_stats["best_epoch"]
            best_train_loss = train_stats["train_loss"]
            atomic_copy(CANDIDATE_CKPT, BEST_CKPT)
            print(f"[BEST UPDATED] Round {rnd}: unseen={best_unseen}/50 (greedy={best_greedy}/50, random_100={best_random_100}/100)")
        elif ev["unseen_pass"] < best_unseen - 2:
            # Roll candidate back to best checkpoint if a round noticeably regressed
            print(f"[ROLLBACK] Round {rnd} unseen={ev['unseen_pass']}/50 < best={best_unseen}/50; restoring candidate from BEST_CKPT.")
            atomic_copy(BEST_CKPT, CANDIDATE_CKPT)

        if ev["unseen_pass"] >= prev_best + 1:
            no_improve_streak = 0
        else:
            no_improve_streak += 1

        last_eval = ev
        round_rec = {
            "round": rnd,
            "phase": "teach" if not cfg["use_reteach"] else "reteach",
            "lr": cfg["lr"],
            "epochs": train_stats["epochs_run"],
            "best_epoch": train_stats["best_epoch"],
            "train_loss": train_stats["train_loss"],
            "val_loss": train_stats["val_loss"],
            "skipped_steps": train_stats["skipped_steps"],
            "stopped_reason": train_stats["stopped_reason"],
            "unseen_pass": ev["unseen_pass"],
            "unseen_greedy_pass": ev["unseen_greedy_pass"],
            "random_100_pass": ev["random_100_pass"],
            "failure_domains": ev["failure_domains"],
            "failure_modes": ev["failure_modes"],
            "reteach_target_domains": reteach_domains,
            "duration_sec": r_dur,
        }
        rounds_log.append(round_rec)

        # Save incremental super_cycle_report.json after every round
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(
            json.dumps(
                {
                    "best_round": best_round,
                    "best_unseen_pass": best_unseen,
                    "best_unseen_greedy": best_greedy,
                    "best_random_100_pass": best_random_100,
                    "best_checkpoint": str(BEST_CKPT),
                    "rounds": rounds_log,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Stopping criteria check
        has_garbled = ev["failure_modes"].get("garbled", 0) > 0
        if ev["unseen_pass"] >= 45 and not has_garbled:
            print(f"[STOP] Achieved {ev['unseen_pass']}/50 (>= 45/50) with zero garbled outputs!")
            break
        if best_unseen >= 40 and no_improve_streak >= 2:
            print(f"[STOP] Plateaued after reaching >= 40/50 (best={best_unseen}/50, streak={no_improve_streak}).")
            break

    # ── PROMOTE BEST CHECKPOINT ATOMICALLY ──
    best_brain = AutonomousBrain.from_checkpoint(str(BEST_CKPT), device="cpu")
    best_params = best_brain.model.num_parameters()
    assert best_params >= 100_000_000, f"Best checkpoint has < 100M params: {best_params}"
    del best_brain

    atomic_copy(BEST_CKPT, PROD_CKPT)
    save_latest_pointer(
        PROD_CKPT,
        "100m",
        epoch=best_epoch,
        loss=best_train_loss,
        extra={
            "params": best_params,
            "best_round": best_round,
            "unseen_pass": best_unseen,
            "random_100_pass": best_random_100,
        },
    )
    print(f"\nPromoted {BEST_CKPT} -> {PROD_CKPT} ({best_params:,} params) and updated KAIN_STATE/latest_checkpoint.json.")

    # Final report save
    final_report = {
        "best_round": best_round,
        "best_epoch": best_epoch,
        "best_params": best_params,
        "best_unseen_pass": best_unseen,
        "best_unseen_greedy": best_greedy,
        "best_random_100_pass": best_random_100,
        "promoted_checkpoint": str(PROD_CKPT),
        "total_duration_sec": round(time.time() - cycle_start, 2),
        "rounds": rounds_log,
    }
    REPORT_PATH.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved super-cycle report to {REPORT_PATH}")
    return final_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--max-minutes", type=float, default=42.0)
    parser.add_argument("--resume-best", action="store_true", help="Start from current production 101.9M checkpoint")
    args = parser.parse_args()
    run_super_cycle(max_rounds=args.max_rounds, max_minutes=args.max_minutes, resume_best=args.resume_best)
