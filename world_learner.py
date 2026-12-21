"""
world_learner.py - Autonomous Continuous World Learner for KAIN AI
Acts like a human with a laptop and an open browser, continuously exploring
the world across science, history, geography, technology, and cosmos,
distilling key concepts, updating KAIN's neural brain weights, and keeping a permanent ledger.
"""

import sys, os, time, json, shutil, urllib.request, urllib.parse, re, threading
from pathlib import Path
from typing import Dict, Any, List

sys.path.insert(0, r"d:\KAIN CORP\KAIN_AI")
os.chdir(r"d:\KAIN CORP\KAIN_AI")

from core import AutonomousBrain

LEDGER_FILE = Path(r"d:\KAIN CORP\KAIN_AI\world_knowledge_ledger.jsonl")

WORLD_TOPICS = [
    # Science & Nature
    {"topic": "Photosynthesis", "domain": "Biology", "query": "Photosynthesis", 
     "summary": "Photosynthesis is the biological process by which plants use sunlight, water, and carbon dioxide to create oxygen and energy."},
    {"topic": "DNA", "domain": "Genetics", "query": "DNA", 
     "summary": "DNA is the hereditary molecule that contains genetic instructions for the development and functioning of living organisms."},
    {"topic": "Evolution", "domain": "Biology", "query": "Evolution", 
     "summary": "Evolution is the process of biological change in inherited traits across generations driven by natural selection."},
    {"topic": "Gravity", "domain": "Physics", "query": "Gravity", 
     "summary": "Gravity is the fundamental natural force that attracts physical objects toward one another based on mass."},
    {"topic": "Solar System", "domain": "Astronomy", "query": "Solar System", 
     "summary": "The Solar System consists of the Sun and the gravitationally bound planets and moons that orbit it."},
    {"topic": "Black hole", "domain": "Astronomy", "query": "Black hole", 
     "summary": "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape."},
    {"topic": "Quantum mechanics", "domain": "Physics", "query": "Quantum mechanics", 
     "summary": "Quantum mechanics is the branch of physics describing matter and radiation at the atomic and subatomic scale."},
    {"topic": "Speed of light", "domain": "Physics", "query": "Speed of light", 
     "summary": "The speed of light in a vacuum is approximately 300,000 kilometers per second and serves as a cosmic speed limit."},
    # Geography & Earth
    {"topic": "Earth", "domain": "Geography", "query": "Earth", 
     "summary": "Earth is the third planet from the Sun and the only astronomical object known to harbor life."},
    {"topic": "Pacific Ocean", "domain": "Geography", "query": "Pacific Ocean", 
     "summary": "The Pacific Ocean is the largest and deepest ocean basin on Earth, covering more than 30 percent of the planet surface."},
    {"topic": "Plate tectonics", "domain": "Geology", "query": "Plate tectonics", 
     "summary": "Plate tectonics is the scientific theory explaining the movement of Earth's lithospheric plates forming mountains and earthquakes."},
    # History & Human Civilization
    {"topic": "Ancient Egypt", "domain": "History", "query": "Ancient Egypt", 
     "summary": "Ancient Egypt was a major civilization in northeast Africa known for hieroglyphs, pyramids, and monumental architecture."},
    {"topic": "Renaissance", "domain": "History", "query": "Renaissance", 
     "summary": "The Renaissance was a fervent cultural period of European history marking the transition from the Middle Ages to modernity."},
    {"topic": "Industrial Revolution", "domain": "History", "query": "Industrial Revolution", 
     "summary": "The Industrial Revolution was the transition to new manufacturing processes powered by steam engines and mechanization."},
    # Technology & Computing
    {"topic": "Artificial intelligence", "domain": "Computer Science", "query": "Artificial intelligence", 
     "summary": "Artificial intelligence is the field of computer science dedicated to creating machines capable of reasoning and learning."},
    {"topic": "Machine learning", "domain": "Computer Science", "query": "Machine learning", 
     "summary": "Machine learning is a subfield of AI where algorithms learn statistical patterns from data without being explicitly programmed."},
    {"topic": "Python programming language", "domain": "Technology", "query": "Python (programming language)", 
     "summary": "Python is a high-level interpreted programming language renowned for clear syntax, versatility, and machine learning libraries."},
    {"topic": "Internet", "domain": "Technology", "query": "Internet", 
     "summary": "The Internet is a global system of interconnected computer networks that communicate using standard Internet protocols."},
]

def fetch_live_browser_page(query: str) -> Dict[str, str]:
    encoded = urllib.parse.quote(query)
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "KAIN-Autonomous-Learner/2.0"})
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return {
            "title": data.get("title", query),
            "url": data.get("content_urls", {}).get("desktop", {}).get("page", f"https://en.wikipedia.org/wiki/{encoded}"),
            "extract": data.get("extract", "")
        }

def log_learned_fact(entry: Dict[str, Any]):
    with open(LEDGER_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

def get_already_learned() -> set:
    if not LEDGER_FILE.exists():
        return set()
    learned = set()
    try:
        with open(LEDGER_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    learned.add(item.get("topic"))
    except Exception:
        pass
    return learned

STOPWORDS = {
    "which", "their", "there", "these", "those", "about", "after", "before", "other",
    "known", "using", "where", "while", "would", "could", "should", "process", "called",
    "region", "system", "consists", "known", "through", "between", "because", "object",
}


def answer_keywords(text: str, limit: int = 6) -> List[str]:
    """Pick the distinctive words of a fact that a correct answer should contain."""
    words = [w.strip(".,;:()\"'").lower() for w in text.split()]
    picked: List[str] = []
    for word in words:
        if len(word) >= 5 and word.isalpha() and word not in STOPWORDS and word not in picked:
            picked.append(word)
    return picked[:limit]


def score_answer(answer: str, keywords: List[str]) -> float:
    """Fraction of the fact's key words that appear in the answer (0.0 - 1.0)."""
    if not keywords:
        return 0.0
    low = answer.lower()
    return sum(1 for k in keywords if k in low) / len(keywords)


def latest_checkpoint_path() -> str:
    """Use the recorded latest checkpoint, so the learner never trains the wrong model."""
    pointer = Path(r"d:\KAIN CORP\KAIN_AI\KAIN_STATE\latest_checkpoint.json")
    if pointer.exists():
        try:
            return json.loads(pointer.read_text(encoding="utf-8"))["latest_checkpoint"]
        except Exception:
            pass
    return r"d:\KAIN CORP\KAIN_AI\kain_100m_checkpoint.pt"


class WorldLearnerAgent:
    def __init__(self, checkpoint_path: str | None = None):
        checkpoint_path = checkpoint_path or latest_checkpoint_path()
        self.checkpoint_path = checkpoint_path
        print(f"[World Learner] Loading AutonomousBrain from {checkpoint_path}...")
        self.brain = AutonomousBrain()
        self.brain.load_checkpoint(checkpoint_path)
        print(f"[World Learner] Ready. Brain step: {self.brain.global_step}, vocab: {len(self.brain.tokenizer)}")

    def learn_topic(self, topic_item: Dict[str, str], epochs: int = 14) -> Dict[str, Any]:
        topic = topic_item["topic"]
        domain = topic_item["domain"]
        query = topic_item["query"]
        summary = topic_item["summary"]

        print(f"\n🌐 [Laptop Browser] Opening live web page: '{query}' ({domain})...")
        try:
            live_page = fetch_live_browser_page(query)
            url = live_page["url"]
            title = live_page["title"]
        except Exception as e:
            url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(query)}"
            title = topic

        learning_dialogue = f"User: What is {topic}?\nKAIN: {summary}"
        print(f"📖 [Reading & Ingesting] Concept: '{topic}'")
        print(f"🔗 [Source URL] {url}")
        print(f"💡 [Distilled Fact] {summary}")

        start_step = self.brain.global_step
        rep = self.brain.feed_text(learning_dialogue, epochs=epochs, domain=f"world_{domain.lower()}", add_bos=True, add_eos=True)
        end_step = self.brain.global_step
        
        # Save checkpoint
        self.brain.save_checkpoint(self.checkpoint_path)

        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "topic": topic,
            "domain": domain,
            "title": title,
            "url": url,
            "summary": summary,
            "loss": round(rep.last_loss, 4),
            "step_before": start_step,
            "step_after": end_step,
            "vocab_size": len(self.brain.tokenizer)
        }
        log_learned_fact(record)
        print(f"🧠 [Neural Weight Update] Loss: {record['loss']} | Step: {end_step} | Checkpoint saved!")
        return record

    def learn_topic_gated(
        self,
        topic_item: Dict[str, str],
        epochs: int = 300,
        pass_score: float = 0.5,
    ) -> Dict[str, Any]:
        """Phase 7: learn a topic, then KEEP it only if KAIN can answer a quiz about it better.

        Steps: ask KAIN the question -> read the fact -> train -> ask again.
        Keep the new weights only when the answer improves or already passes;
        otherwise reload the checkpoint saved before the lesson (rollback).
        """
        topic = topic_item["topic"]
        domain = topic_item["domain"]
        query = topic_item["query"]
        summary = topic_item["summary"]

        source_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(query)}"
        try:
            live_page = fetch_live_browser_page(query)
            source_url = live_page["url"]
            if live_page.get("extract"):
                summary = live_page["extract"][:600]
        except Exception:
            pass

        question = f"Question: What is {topic}?\nAnswer:"
        keywords = answer_keywords(summary)

        print(f"\n\n [Quiz Gate] Topic: '{topic}' | keywords: {keywords}")
        before_answer = self.brain.generate(question, max_new_tokens=40, temperature=0.0)
        before_score = score_answer(before_answer, keywords)
        print(f"\n Before: score {before_score:.2f} | {before_answer.strip()[:70]!r}")

        rollback_path = Path(self.checkpoint_path).with_name("_lesson_rollback.pt")
        shutil.copy2(self.checkpoint_path, rollback_path)

        # Train in exactly the format the quiz uses, otherwise the lesson can
        # never reach the question being tested.
        dialogue = f"{question} {summary}"
        start_step = self.brain.global_step
        try:
            report = self.brain.feed_text(dialogue, epochs=epochs, domain=f"world_{domain.lower()}")
        except Exception as error:
            self.brain.load_checkpoint(str(rollback_path))
            rollback_path.unlink(missing_ok=True)
            return {"ok": False, "topic": topic, "kept": False, "reason": f"training error: {error}"}

        trained_step = self.brain.global_step
        after_answer = self.brain.generate(question, max_new_tokens=40, temperature=0.0)
        after_score = score_answer(after_answer, keywords)
        improved = after_score > before_score
        already_good = after_score >= pass_score
        kept = improved or already_good
        print(f"\n After:  score {after_score:.2f} | {after_answer.strip()[:70]!r}  -> keep={kept}")

        if kept:
            self.brain.save_checkpoint(self.checkpoint_path)
            rollback_path.unlink(missing_ok=True)
        else:
            self.brain.load_checkpoint(str(rollback_path))
            rollback_path.unlink(missing_ok=True)

        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "quiz_gated",
            "topic": topic,
            "domain": domain,
            "url": source_url,
            "summary": summary[:400],
            "keywords": keywords,
            "quiz": question,
            "answer_before": before_answer.strip()[:300],
            "answer_after": after_answer.strip()[:300],
            "score_before": round(before_score, 3),
            "score_after": round(after_score, 3),
            "kept": kept,
            "loss": round(report.last_loss, 4),
            "step_before": start_step,
            "step_after": trained_step,
            "step_kept_after_rollback": self.brain.global_step,
        }
        log_learned_fact(record)
        print(f"\n [Quiz Gate] kept={kept} | ledger: {LEDGER_FILE.name}")
        return record

    def run_batch(self, max_topics: int = 18, gated: bool = True):
        print(f"\n🚀 [World Learner] Ingesting {max_topics} foundational world topics...")
        for i, item in enumerate(WORLD_TOPICS[:max_topics], 1):
            print(f"\n--- Lesson {i}/{max_topics} ---")
            if gated:
                self.learn_topic_gated(item)
            else:
                self.learn_topic(item, epochs=14)
            time.sleep(1.0)
        print("\n🎉 [World Learner] Batch complete! Checkpoint updated and saved.")

if __name__ == "__main__":
    agent = WorldLearnerAgent()
    agent.run_batch(max_topics=18)
