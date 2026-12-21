"""
Build Complete Multi-Domain Unified SFT Curriculum for KAIN 100M
================================================================
Covers all 8 cognitive domains with natural, articulate responses,
varied phrasings, and mathematical/coding/scientific reasoning examples.
Saves to data/kain_unified_corpus.json for single-pass shuffled SFT.
"""

import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(r"d:\KAIN CORP\KAIN_AI")
OUT_FILE = ROOT / "data" / "kain_unified_corpus.json"


def build_math_and_coding_lessons() -> List[Dict[str, str]]:
    lessons: List[Dict[str, str]] = []

    # Multiplication
    for a in range(3, 15):
        for b in range(4, 9):
            lessons.append({
                "prompt": f"What is {a} times {b}?",
                "response": f"{a} times {b} equals {a * b}."
            })

    # Addition
    for i in range(60):
        a = 12 + i * 3
        b = 7 + (i * 5) % 43
        lessons.append({
            "prompt": f"What is {a} plus {b}?",
            "response": f"{a} plus {b} equals {a + b}."
        })

    # Subtraction
    for i in range(50):
        a = 80 + i * 4
        b = 15 + (i * 7) % 60
        lessons.append({
            "prompt": f"What is {a} minus {b}?",
            "response": f"{a} minus {b} equals {a - b}."
        })

    # Exact Division
    for i in range(40):
        b = 2 + (i % 11)
        ans = 3 + (i * 2) % 29
        a = b * ans
        lessons.append({
            "prompt": f"What is {a} divided by {b}?",
            "response": f"{a} divided by {b} equals {ans}."
        })

    # Squares & Square Roots
    for n in range(2, 17):
        lessons.append({
            "prompt": f"What is {n} squared?",
            "response": f"{n} squared equals {n * n}."
        })
        lessons.append({
            "prompt": f"What is the square root of {n * n}?",
            "response": f"The square root of {n * n} is {n}."
        })

    # Percentages
    pct_cases = [
        (10, 50), (10, 200), (20, 150), (25, 80), (25, 200),
        (50, 120), (50, 200), (50, 360), (75, 100), (75, 200),
        (10, 90), (20, 250), (30, 100), (40, 50), (60, 150),
        (5, 200), (15, 200), (25, 400), (50, 90), (80, 125),
    ]
    for p, base in pct_cases:
        val = (p * base) // 100
        lessons.append({
            "prompt": f"What is {p} percent of {base}?",
            "response": f"{p} percent of {base} equals {val}."
        })

    # Linear Equations
    for i in range(1, 21):
        x = i + 1
        coeff = 2 + (i % 4)
        const = 3 + (i % 7)
        rhs = coeff * x + const
        lessons.append({
            "prompt": f"Solve for x: {coeff}x + {const} = {rhs}",
            "response": f"Subtracting {const} gives {coeff}x = {rhs - const}, so x = {x}."
        })

    # Conceptual Math
    math_concepts = [
        ("What is an integral in calculus?", "An integral measures accumulation and the area under a curve, serving as the antiderivative of a function."),
        ("What is the sum of angles in a quadrilateral?", "The interior angles of a quadrilateral sum to 360 degrees."),
        ("What is 0 factorial?", "By mathematical convention, 0 factorial equals 1."),
        ("What is 5 factorial?", "5 factorial (5!) equals 120."),
        ("What is inductive reasoning?", "Inductive reasoning draws general conclusions or patterns from specific observations."),
        ("What is the Fibonacci sequence?", "The Fibonacci sequence is a series where each number is the sum of the previous two, starting 1, 1, 2, 3, 5, 8."),
        ("What is Euler's number e approximately?", "Euler's number e is an irrational mathematical constant approximately equal to 2.71828."),
        ("What is the perimeter of a square with side 5?", "The perimeter of a square with side length 5 is 20."),
        ("What is the area of a rectangle with width 6 and height 9?", "The area of a rectangle with width 6 and height 9 is 54."),
        ("What is the area of a triangle with base 10 and height 6?", "The area of a triangle with base 10 and height 6 is 30."),
        ("How many degrees are in a right angle?", "A right angle measures exactly 90 degrees."),
        ("What is the least common multiple of 4 and 6?", "The least common multiple of 4 and 6 is 12."),
    ]
    for p, r in math_concepts:
        lessons.append({"prompt": p, "response": r})

    # Python Expression Outputs
    for i in range(1, 36):
        lessons.append({
            "prompt": f"In Python, what is the output of print({i} + {i * 2})?",
            "response": f"The output is {i + i * 2}."
        })
        lessons.append({
            "prompt": f"In Python, what is len([0] * {i + 2})?",
            "response": f"The length of the list is {i + 2}."
        })

    # Number sequences
    for step in range(2, 17):
        seq = [step * i for i in range(1, 5)]
        nxt = step * 5
        lessons.append({
            "prompt": f"What is the next number in the sequence: {', '.join(map(str, seq))}, ...?",
            "response": f"Adding {step} at each step gives the next number: {nxt}."
        })

    return lessons


def build_remaining_domain_lessons() -> List[Dict[str, str]]:
    lessons: List[Dict[str, str]] = []

    # Remaining Biology & Chemistry
    bio_chem = [
        ("What is the study of fungi called?", "The scientific study of fungi is called mycology."),
        ("What is the study of plants called?", "The scientific study of plants is called botany."),
        ("What is the study of animals called?", "The scientific study of animals is called zoology."),
        ("What is the study of microorganisms called?", "The scientific study of microorganisms is called microbiology."),
        ("What is oxidation?", "Oxidation is a chemical reaction involving the loss of electrons by a molecule, atom, or ion."),
        ("What is reduction in chemistry?", "Reduction is a chemical reaction involving the gain of electrons by a molecule, atom, or ion."),
        ("What is a noble gas?", "A noble gas is a chemically inert element in Group 18 with a full valence electron shell."),
        ("What vitamin is produced when skin is exposed to sunlight?", "Vitamin D is synthesized in the skin upon exposure to ultraviolet B sunlight."),
        ("What is an ecosystem?", "An ecosystem is a biological community of interacting organisms and their physical environment."),
        ("What is biodiversity?", "Biodiversity refers to the variety and variability of life forms and species on Earth."),
        ("What is the difference between a virus and bacteria?", "Bacteria are single-celled living organisms, whereas viruses require a living host cell to replicate."),
        ("What is fermentation?", "Fermentation is an anaerobic metabolic process in which yeast or bacteria convert sugar into alcohol or acids."),
        ("What is the atomic mass unit based on?", "The unified atomic mass unit is defined as one-twelfth of the mass of a carbon-12 atom."),
        ("What is the difference between a list and a tuple?", "In Python, lists are mutable and use square brackets [], while tuples are immutable and use parentheses ()."),
        ("What is binary search?", "Binary search is an O(log n) algorithm on sorted arrays that repeatedly divides the search interval in half."),
        ("What is a class in object-oriented programming?", "A class is a blueprint or template for creating objects with shared attributes and methods."),
        ("What is a thread?", "A thread is the smallest lightweight unit of execution within a process."),
        ("What is a greedy algorithm?", "A greedy algorithm makes the locally optimal choice at each step in hopes of finding a global optimum."),
        ("What does SELECT * FROM users do in SQL?", "SELECT * FROM users retrieves all columns and rows from the users table."),
        ("What is REST in web development?", "REST (Representational State Transfer) is a stateless architectural style for web APIs built over HTTP."),
        ("What is GraphQL?", "GraphQL is a query language for APIs that lets clients request the exact data fields they need."),
        ("What is unit testing?", "Unit testing verifies the behavior of individual functions or software components in isolation."),
        ("What is a regular expression?", "A regular expression is a sequence of characters defining a search pattern for matching strings."),
    ]
    for p, r in bio_chem:
        lessons.append({"prompt": p, "response": r})

    # Remaining History + History question variants
    history_qa = [
        ("When did World War II take place?", "World War II lasted from September 1, 1939 to September 2, 1945."),
        ("When did World War I begin?", "World War I began in July 1914."),
        ("When did World War I end?", "World War I ended with the Armistice of November 11, 1918."),
        ("Who was the first emperor of Rome?", "Caesar Augustus (Octavian) became the first Emperor of Rome in 27 BC."),
        ("When was the Industrial Revolution?", "The Industrial Revolution began around 1760 in Great Britain."),
        ("Who was the first President of the United States?", "George Washington was the first President of the United States."),
        ("When did Apollo 11 land on the Moon?", "Apollo 11 landed on the Moon on July 20, 1969, with Neil Armstrong walking on the lunar surface."),
        ("Who wrote the Declaration of Independence?", "Thomas Jefferson was the principal author of the Declaration of Independence."),
        ("In what year was the Declaration of Independence signed?", "The Declaration of Independence was adopted in 1776."),
        ("What was the Renaissance?", "The Renaissance was a European cultural and artistic rebirth spanning roughly the 14th to 17th centuries."),
        ("Who invented the movable-type printing press in Europe?", "Johannes Gutenberg invented the movable-type printing press in Europe."),
        ("When did the Berlin Wall fall?", "The Berlin Wall fell in November 1989."),
        ("When did the French Revolution begin?", "The French Revolution began in 1789."),
        ("Who was the first woman to win a Nobel Prize?", "Marie Curie was the first woman to win a Nobel Prize."),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
        ("Who invented the telephone?", "Alexander Graham Bell invented the practical telephone."),
        ("Who invented the practical incandescent light bulb?", "Thomas Edison developed the practical incandescent light bulb."),
        ("Who achieved the first powered airplane flight?", "The Wright brothers achieved the first powered airplane flight in 1903."),
        ("When did the Titanic sink?", "The RMS Titanic sank in April 1912."),
        ("What ancient civilization built the pyramids of Giza?", "Ancient Egypt built the pyramids of Giza."),
        ("What ancient civilization developed democracy in Athens?", "Ancient Greece developed democracy in Athens."),
        ("Who was the Macedonian king who conquered the Persian Empire?", "Alexander the Great conquered the Persian Empire."),
        ("What empire was ruled by Julius Caesar as dictator?", "Julius Caesar served as dictator of the Roman Republic in Rome."),
        ("When did the Roman Empire fall in the West?", "The Western Roman Empire fell in 476 AD."),
        ("What trade route connected China and the Mediterranean?", "The Silk Road connected China and the Mediterranean world."),
        ("Who sailed across the Atlantic in 1492?", "Christopher Columbus sailed across the Atlantic in 1492."),
        ("Who led the Indian independence movement with nonviolence?", "Mahatma Gandhi led India's independence movement with nonviolence."),
        ("In what year did India gain independence?", "India gained independence in 1947."),
        ("Who was the first human in space?", "Yuri Gagarin became the first human in space in 1961."),
        ("In what year was the Soviet Union dissolved?", "The Soviet Union was dissolved in 1991."),
        ("Who formulated the theory of relativity?", "Albert Einstein formulated the theory of relativity."),
        ("Who formulated the laws of motion and universal gravitation?", "Isaac Newton formulated the laws of motion and universal gravitation."),
        ("Who proposed the theory of evolution by natural selection?", "Charles Darwin proposed the theory of evolution by natural selection."),
        ("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928."),
        ("Who created the World Wide Web?", "Tim Berners-Lee created the World Wide Web in 1989."),
        ("What was the Magna Carta?", "Signed in 1215, the Magna Carta was a royal charter limiting the king's power under the law and protecting rights."),
        ("Who was the first female Prime Minister of the United Kingdom?", "Margaret Thatcher was the first female Prime Minister of the United Kingdom."),
        ("Who was Nelson Mandela?", "Nelson Mandela was an anti-apartheid leader who became the first Black President of South Africa."),
        ("What cold conflict lasted from 1947 to 1991 between the US and USSR?", "The Cold War was the geopolitical rivalry between the United States and the Soviet Union from 1947 to 1991."),
        ("When was the United Nations founded?", "The United Nations was founded in 1945."),
    ]
    for p, r in history_qa:
        lessons.append({"prompt": p, "response": r})
        lessons.append({"prompt": f"History question: {p}", "response": r})

    # Remaining Philosophy + Explain briefly variants
    philosophy_qa = [
        ("What is the Socratic method?", "The Socratic method is a cooperative dialogue using disciplined questions to stimulate critical thinking."),
        ("What is utilitarianism?", "Utilitarianism, pioneered by Bentham and Mill, holds that the best action maximizes overall happiness for the greatest number."),
        ("What is Occam's razor?", "Occam's razor states that the simplest explanation making the fewest assumptions should be preferred."),
        ("What does Cogito ergo sum mean?", "Cogito ergo sum is Rene Descartes' phrase meaning 'I think, therefore I am'."),
        ("What is epistemology?", "Epistemology is the philosophical study of knowledge, belief, and justification."),
        ("What is existentialism?", "Existentialism emphasizes individual existence, freedom, choice, and creating one's own meaning."),
        ("What is stoicism?", "Stoicism teaches virtue, reason, and emotional self-control over what lies within our control."),
        ("What is empiricism?", "Empistemology based on observation: empiricism holds that knowledge comes from sensory experience and observation."),
        ("What is rationalism?", "Rationalism holds that reason and logic are the primary sources of knowledge."),
        ("What is deontology?", "Deontology, associated with Immanuel Kant, is an ethical framework grounded in moral duty and rules."),
        ("What is virtue ethics?", "Virtue ethics, rooted in Aristotle, focuses on developing moral character and virtues."),
        ("What is metaphysics?", "Metaphysics is the branch of philosophy examining the fundamental nature of reality, being, and existence."),
        ("What is aesthetics?", "Aesthetics is the philosophical study of beauty, art, and taste."),
        ("What is a syllogism?", "A syllogism is a form of deductive logic deriving a conclusion from two premises."),
        ("What is an ad hominem fallacy?", "An ad hominem fallacy attacks the person making an argument rather than the argument itself."),
        ("What is a straw man fallacy?", "A straw man fallacy misrepresents or distorts an opponent's argument to make it easier to attack."),
        ("What is Plato's Allegory of the Cave about?", "Plato's Allegory of the Cave contrasts illusory shadows of sensory perception with true philosophical reality."),
        ("What is determinism?", "Determinism is the view that every event is necessitated by prior causes, challenging free will."),
        ("What is skepticism in philosophy?", "Skepticism questions the possibility of certainty and encourages critical doubt."),
        ("What is pragmatism?", "Pragmatism evaluates beliefs and truth by their practical consequences and usefulness."),
        ("What is nihilism?", "Nihilism is the philosophical rejection of objective meaning, intrinsic value, or moral absolutes."),
        ("What is the categorical imperative?", "Immanuel Kant's categorical imperative is a universal moral duty applying unconditionally to all rational agents."),
        ("What is social contract theory?", "Social contract theory holds that legitimate government rests on the consent of its citizens."),
        ("Who wrote The Republic?", "The Greek philosopher Plato wrote The Republic."),
        ("Who wrote Nicomachean Ethics?", "The Greek philosopher Aristotle wrote Nicomachean Ethics."),
        ("Who wrote Critique of Pure Reason?", "Immanuel Kant wrote Critique of Pure Reason."),
        ("Who wrote Meditations on Stoic philosophy?", "Roman Emperor Marcus Aurelius wrote Meditations."),
        ("What is dualism in philosophy of mind?", "Dualism holds that the mind and physical body are fundamentally separate substances."),
        ("What is materialism?", "Materialism is the view that only physical matter and its interactions truly exist."),
        ("What is falsifiability in science?", "Proposed by Karl Popper, falsifiability requires scientific claims to be testable and potentially disproven."),
    ]
    for p, r in philosophy_qa:
        lessons.append({"prompt": p, "response": r})
        lessons.append({"prompt": f"Explain briefly: {p}", "response": r})

    # Remaining AI / NLP
    ai_qa = [
        ("What is deep learning?", "Deep learning is a subset of machine learning using multi-layered neural networks."),
        ("What is supervised learning?", "Supervised learning trains models on labeled input-output examples."),
        ("What is reinforcement learning?", "Reinforcement learning trains an agent to maximize cumulative reward through interaction with an environment."),
        ("What is natural language processing?", "Natural language processing (NLP) enables computers to understand, interpret, and generate human language."),
    ]
    for p, r in ai_qa:
        lessons.append({"prompt": p, "response": r})

    return lessons


def main():
    from build_unified_curriculum import build_encyclopedic_lessons

    merged: List[Dict[str, str]] = []
    seen = set()

    # 1. Existing core + AI teacher pairs
    for path in (ROOT / "data" / "kain_instruct_corpus.json", ROOT / "data" / "ai_teacher_corpus.json"):
        if path.exists():
            items = json.loads(path.read_text(encoding="utf-8"))
            for item in items:
                p = item.get("prompt", "").strip()
                r = item.get("response", "").strip()
                if p and r and p not in seen:
                    seen.add(p)
                    merged.append({"prompt": p, "response": r})

    # 2. Encyclopedic + Remaining + Math/Coding
    for item in build_encyclopedic_lessons() + build_remaining_domain_lessons() + build_math_and_coding_lessons():
        p = item["prompt"].strip()
        r = item["response"].strip()
        if p and r and p not in seen:
            seen.add(p)
            merged.append({"prompt": p, "response": r})

    OUT_FILE.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Complete unified curriculum built: {len(merged)} unique pairs -> {OUT_FILE}")


if __name__ == "__main__":
    main()
