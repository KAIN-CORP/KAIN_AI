"""
Generate 100 Varied Random Mathematics Questions, Train KAIN 100M with Replay, and Test All 100
"""

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Any

ROOT = Path(r"d:\KAIN CORP\KAIN_AI")
MATH_FILE = ROOT / "data" / "math_100_corpus.json"
MASTER_FILE = ROOT / "data" / "kain_master_corpus.json"
RESULTS_FILE = ROOT / "math_100_test_results.json"


def build_100_varied_math() -> List[Dict[str, Any]]:
    rng = random.Random(20261206)
    items: List[Dict[str, Any]] = []
    seen = set()

    def add(prompt: str, response: str, kw: str):
        if prompt not in seen:
            seen.add(prompt)
            items.append({"prompt": prompt, "response": response, "keyword": kw})

    # 1. Arithmetic mix (20)
    while len(items) < 20:
        op = rng.choice(["+", "-", "*", "/"])
        if op == "+":
            a, b = rng.randint(25, 450), rng.randint(15, 350)
            add(f"Calculate {a} + {b}.", f"{a} + {b} equals {a + b}.", str(a + b))
        elif op == "-":
            a = rng.randint(120, 600)
            b = rng.randint(15, a - 10)
            add(f"Calculate {a} - {b}.", f"{a} - {b} equals {a - b}.", str(a - b))
        elif op == "*":
            a, b = rng.randint(11, 29), rng.randint(4, 19)
            add(f"Calculate {a} * {b}.", f"{a} * {b} equals {a * b}.", str(a * b))
        else:
            b = rng.randint(3, 18)
            ans = rng.randint(6, 45)
            a = b * ans
            add(f"Calculate {a} / {b}.", f"{a} / {b} equals {ans}.", str(ans))

    # 2. Powers, Roots, Modulo & Factorials (15)
    for base, exp in [(2, 6), (2, 7), (2, 8), (3, 4), (5, 3), (4, 3)]:
        val = base ** exp
        add(f"What is {base} to the power of {exp}?", f"{base} to the power of {exp} equals {val}.", str(val))
    for n in [17, 18, 19, 20, 25]:
        add(f"What is {n} squared?", f"{n} squared equals {n * n}.", str(n * n))
    for a, b in [(47, 5), (83, 9), (100, 7), (55, 6)]:
        add(f"What is {a} modulo {b}?", f"{a} modulo {b} equals {a % b}.", str(a % b))

    # 3. Percentages & Averages (15)
    for pct, base in [(15, 300), (35, 200), (45, 200), (12, 250), (80, 150), (60, 250), (25, 320), (5, 400)]:
        val = (pct * base) // 100
        add(f"Find {pct}% of {base}.", f"{pct}% of {base} is {val}.", str(val))
    for nums in [(10, 20, 30), (12, 18, 24), (15, 25, 35, 45), (8, 12, 16, 20), (50, 70, 90), (4, 8, 12, 16), (20, 40, 60)]:
        avg = sum(nums) // len(nums)
        s = ", ".join(map(str, nums))
        add(f"What is the average of {s}?", f"The average of {s} is {avg}.", str(avg))

    # 4. Algebra: Linear & Quadratic (15)
    for i in range(1, 11):
        x = rng.randint(2, 18)
        m = rng.randint(2, 7)
        c = rng.randint(1, 15)
        rhs = m * x - c
        add(f"Solve for x: {m}x - {c} = {rhs}", f"Adding {c} gives {m}x = {rhs + c}, so x = {x}.", str(x))
    for x in [5, 7, 8, 11, 12]:
        add(f"If x^2 = {x*x} and x > 0, what is x?", f"Taking the positive square root of {x*x} gives x = {x}.", str(x))

    # 5. Geometry (15)
    for side in [6, 7, 9, 11]:
        add(f"What is the area of a square with side {side}?", f"The area of a square with side {side} is {side * side}.", str(side * side))
    for w, h in [(5, 8), (7, 12), (9, 10), (4, 15)]:
        add(f"What is the perimeter of a rectangle with length {w} and width {h}?", f"The perimeter is 2 * ({w} + {h}) = {2 * (w + h)}.", str(2 * (w + h)))
    for b, h in [(8, 5), (12, 7), (14, 6), (20, 9)]:
        add(f"What is the area of a triangle with base {b} and height {h}?", f"The area is 1/2 * {b} * {h} = {(b * h) // 2}.", str((b * h) // 2))
    for s in [3, 4, 5]:
        add(f"What is the volume of a cube with side {s}?", f"The volume of a cube with side {s} is {s ** 3}.", str(s ** 3))

    # 6. Word Problems, Speed/Distance, Logarithms, Trig, GCD/LCM (20)
    word_problems = [
        ("If a car travels at 60 km/h for 3 hours, how far does it go?", "Distance equals speed times time: 60 * 3 = 180 kilometers.", "180"),
        ("If a train travels 240 km in 4 hours, what is its average speed?", "Speed equals distance divided by time: 240 / 4 = 60 km/h.", "60"),
        ("What is the greatest common divisor of 24 and 36?", "The greatest common divisor (GCD) of 24 and 36 is 12.", "12"),
        ("What is the greatest common divisor of 18 and 27?", "The greatest common divisor (GCD) of 18 and 27 is 9.", "9"),
        ("What is the least common multiple of 6 and 8?", "The least common multiple (LCM) of 6 and 8 is 24.", "24"),
        ("What is the least common multiple of 5 and 7?", "The least common multiple (LCM) of 5 and 7 is 35.", "35"),
        ("What is log base 10 of 100?", "Log base 10 of 100 is 2.", "2"),
        ("What is log base 10 of 1000?", "Log base 10 of 1000 is 3.", "3"),
        ("What is log base 2 of 32?", "Log base 2 of 32 is 5.", "5"),
        ("What is 6 factorial?", "6 factorial (6!) equals 720.", "720"),
        ("What is 4 factorial?", "4 factorial (4!) equals 24.", "24"),
        ("What is 1/2 + 1/4?", "1/2 + 1/4 equals 3/4 (or 0.75).", "3/4"),
        ("What is 3/4 as a decimal?", "3/4 as a decimal is 0.75.", "0.75"),
        ("What is 1/5 as a percentage?", "1/5 as a percentage is 20%.", "20%"),
        ("What is sin(30 degrees)?", "sin(30 degrees) equals 0.5.", "0.5"),
        ("What is cos(0 degrees)?", "cos(0 degrees) equals 1.", "1"),
        ("If a fair 6-sided die is rolled, what is the probability of rolling a 4?", "The probability of rolling a 4 on a fair 6-sided die is 1/6.", "1/6"),
        ("What is the third angle of a triangle with angles 50 and 60 degrees?", "Since angles sum to 180, the third angle is 180 - 50 - 60 = 70 degrees.", "70"),
        ("How many prime numbers are there between 1 and 10?", "There are 4 prime numbers between 1 and 10: 2, 3, 5, and 7.", "4"),
        ("What is the sum of the first 5 positive integers?", "1 + 2 + 3 + 4 + 5 equals 15.", "15"),
    ]
    for p, r, k in word_problems:
        add(p, r, k)

    return items[:100]


def main():
    math_items = build_100_varied_math()
    assert len(math_items) == 100, f"Expected 100, got {len(math_items)}"
    MATH_FILE.write_text(json.dumps(math_items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(math_items)} varied math questions -> {MATH_FILE}")

    # Merge into master corpus
    master = json.loads(MASTER_FILE.read_text(encoding="utf-8")) if MASTER_FILE.exists() else []
    seen = {x["prompt"].strip() for x in master}
    for x in math_items:
        if x["prompt"] not in seen:
            seen.add(x["prompt"])
            master.append({"prompt": x["prompt"], "response": x["response"]})
    MASTER_FILE.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated master corpus: {len(master)} total pairs")

    # Train 100M with Balanced Experience Replay (100 math * 2 + 200 replay pairs)
    from kain_instruct_trainer import KainInstructTrainer, InstructDataset
    trainer = KainInstructTrainer(model_target="100m", data_file=str(MATH_FILE), max_seq_len=256)
    replay = random.sample(master, min(len(master), 200))
    train_pool = [{"prompt": x["prompt"], "response": x["response"]} for x in math_items] * 2 + replay
    random.shuffle(train_pool)
    trainer.dataset = InstructDataset(trainer.tokenizer, train_pool, max_seq_len=256)
    trainer.train(epochs=20, lr=2e-4, batch_size=16)

    # Test all 100 math questions live
    from benchmark_tester import BenchmarkGenerator
    gen = BenchmarkGenerator(tier="100m")
    results = []
    passed = 0
    t0 = time.time()
    for i, item in enumerate(math_items, 1):
        ans = gen.generate(item["prompt"], max_tokens=65)
        ok = item["keyword"].lower() in ans.lower()
        if ok:
            passed += 1
        results.append({
            "num": i,
            "prompt": item["prompt"],
            "expected_keyword": item["keyword"],
            "answer": ans,
            "status": "PASS" if ok else "FAIL"
        })
    elapsed = round(time.time() - t0, 2)
    report = {"total": 100, "passed": passed, "accuracy_pct": passed, "elapsed_seconds": elapsed, "results": results}
    RESULTS_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"MATH 100 TEST COMPLETE: {passed}/100 Passed ({passed}%) in {elapsed}s")


if __name__ == "__main__":
    main()
