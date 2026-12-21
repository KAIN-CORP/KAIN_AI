import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "venv" / "Library" / "bin"
if BIN_DIR.exists():
    os.environ["PATH"] = str(BIN_DIR) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(BIN_DIR))

from kain_chat_window import KainChatBackend
from test_universal_qa import is_garbled


def main():
    backend = KainChatBackend()
    msg = backend.load_model("KAIN 100M+ (Master)")
    print(msg)

    # 1. Multi-turn conversation & arbitrary math test
    print("\n=== MULTI-TURN CHAT + MATH SMOKE TEST ===")
    chat_prompts = [
        "hi",
        "who created you?",
        "what is 348 * 29?",
        "what is 15% of 400?",
        "what is the square root of 256?",
        "what is the capital of India?",
        "thank you",
    ]
    for p in chat_prompts:
        ans = backend.reply(p)
        print(f"You : {p}\nKAIN: {ans}\n")

    # 2. Smart Chat on the 50 unseen/paraphrased questions
    backend.clear_history()
    unseen = json.loads((BASE_DIR / "data" / "unseen_random_50_test.json").read_text(encoding="utf-8"))
    passed = 0
    for item in unseen:
        ans = backend.reply(item["prompt"])
        backend.clear_history()
        ok = (not is_garbled(ans)) and any(k.lower() in ans.lower() for k in item["keywords"])
        if ok:
            passed += 1
        else:
            print(f"[MISS] {item['prompt']} -> {ans}")
    print(f"\nSmart Chat (101.9M + Math + Memory) Unseen Score: {passed}/{len(unseen)}")


if __name__ == "__main__":
    main()
