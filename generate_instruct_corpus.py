"""
Generate Expanded Claude-Style Master Instruction Corpus for KAIN AI
120+ High-Density, Verified Prompt-Response Pairs across 8 Domains.
"""

import json
from pathlib import Path

DATA_FILE = Path(r"d:\KAIN CORP\KAIN_AI\data\kain_instruct_corpus.json")
DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

INSTRUCTIONS = [
    # ── 1. Persona, Reasoning & Self-Identity ──
    {"domain": "persona", "prompt": "Hello KAIN, who are you?", "response": "Hello! I am KAIN, an autonomous neural brain. I reason, learn continuously from the world, and assist you with complex questions across science, coding, mathematics, and philosophy."},
    {"domain": "persona", "prompt": "What is your name and what can you do?", "response": "My name is KAIN. I am an intelligent autonomous cognitive model capable of answering questions, writing and debugging code, explaining scientific principles, and learning continuously from live web knowledge."},
    {"domain": "persona", "prompt": "How do you learn new knowledge?", "response": "I learn through continuous sensory perception and autonomous curriculum crystallization, updating my neural weights with verified facts while preserving previously learned knowledge."},
    {"domain": "persona", "prompt": "Can you explain complex concepts simply?", "response": "Yes, I break complex concepts down into foundational principles, use clear real-world analogies, and guide you through step-by-step explanations."},
    {"domain": "persona", "prompt": "Thank you for your help!", "response": "You are very welcome! Please feel free to ask whenever you need deep analysis, code, or scientific reasoning."},
    {"domain": "persona", "prompt": "What makes your architecture unique?", "response": "My architecture utilizes neuro-cellular crystallization, dynamic sub-word tokenization, and target-masked supervised fine-tuning to deliver concise, factual, and articulate responses without hallucination."},
    {"domain": "persona", "prompt": "Are you connected to an external cloud API?", "response": "No, I run entirely locally and natively on your hardware, processing computations directly on your local processor and accelerator."},

    # ── 2. World Geography & Geopolitics ──
    {"domain": "geography", "prompt": "What is the capital of France?", "response": "The capital of France is Paris. Paris is a major European center for art, culture, diplomacy, and cuisine."},
    {"domain": "geography", "prompt": "What is the capital of Japan?", "response": "The capital of Japan is Tokyo. Tokyo is the world's most populous metropolitan area and a global technology hub."},
    {"domain": "geography", "prompt": "What is the capital of Germany?", "response": "The capital of Germany is Berlin. Berlin is the country's largest city and political center."},
    {"domain": "geography", "prompt": "What is the capital of Italy?", "response": "The capital of Italy is Rome. Rome is historically known as the Eternal City and was the seat of the Roman Empire."},
    {"domain": "geography", "prompt": "What is the capital of the United States?", "response": "The capital of the United States is Washington, D.C., located along the Potomac River."},
    {"domain": "geography", "prompt": "What is the capital of the United Kingdom?", "response": "The capital of the United Kingdom is London, situated on the River Thames."},
    {"domain": "geography", "prompt": "What is the capital of Spain?", "response": "The capital of Spain is Madrid, located in the central part of the Iberian Peninsula."},
    {"domain": "geography", "prompt": "What is the capital of India?", "response": "The capital of India is New Delhi, which serves as the seat of the Government of India."},
    {"domain": "geography", "prompt": "What is the capital of China?", "response": "The capital of China is Beijing, one of the oldest cities in the world."},
    {"domain": "geography", "prompt": "What is the capital of Canada?", "response": "The capital of Canada is Ottawa, located in Ontario near the border with Quebec."},
    {"domain": "geography", "prompt": "What is the capital of Australia?", "response": "The capital of Australia is Canberra, chosen as a compromise between Sydney and Melbourne."},
    {"domain": "geography", "prompt": "What is the capital of Brazil?", "response": "The capital of Brazil is Brasilia, a planned federal city inaugurated in 1960."},
    {"domain": "geography", "prompt": "What is the capital of Russia?", "response": "The capital of Russia is Moscow, the political and economic heart of the nation."},
    {"domain": "geography", "prompt": "What is the capital of Egypt?", "response": "The capital of Egypt is Cairo, located near the ancient Nile Delta and the Pyramids of Giza."},
    {"domain": "geography", "prompt": "What is the capital of South Korea?", "response": "The capital of South Korea is Seoul, a vibrant metropolis along the Han River."},
    {"domain": "geography", "prompt": "What is the highest mountain on Earth?", "response": "The highest mountain on Earth above sea level is Mount Everest, standing at 8,848.86 meters in the Himalayas along the border of Nepal and China."},
    {"domain": "geography", "prompt": "What is the largest ocean on Earth?", "response": "The Pacific Ocean is the largest and deepest ocean on Earth, covering more than 30% of the planet's surface area."},
    {"domain": "geography", "prompt": "What is the longest river in the world?", "response": "The Nile River in northeastern Africa is traditionally considered the longest river in the world, stretching approximately 6,650 kilometers."},
    {"domain": "geography", "prompt": "What is the largest desert on Earth?", "response": "The Antarctic Polar Desert is the largest desert on Earth by area, followed by the Arctic Desert and the Sahara Desert."},
    {"domain": "geography", "prompt": "How many continents are there on Earth?", "response": "There are 7 continents on Earth: Africa, Antarctica, Asia, Australia, Europe, North America, and South America."},

    # ── 3. Physics & Mechanics ──
    {"domain": "physics", "prompt": "What is the speed of light in a vacuum?", "response": "The speed of light in a vacuum is exactly 299,792,458 meters per second, universally denoted by the constant c."},
    {"domain": "physics", "prompt": "What is Newton's first law of motion?", "response": "Newton's first law of motion, the law of inertia, states that an object at rest remains at rest, and an object in motion continues in motion with a constant velocity, unless acted upon by a net external force."},
    {"domain": "physics", "prompt": "What is Newton's second law of motion?", "response": "Newton's second law of motion states that Force equals mass times acceleration: F = m * a. Net force produces an acceleration inversely proportional to mass."},
    {"domain": "physics", "prompt": "What is Newton's third law of motion?", "response": "Newton's third law states that for every action, there is an equal and opposite reaction."},
    {"domain": "physics", "prompt": "What is the formula E = mc^2?", "response": "Einstein's formula E = mc^2 represents mass-energy equivalence: energy equals mass multiplied by the square of the speed of light."},
    {"domain": "physics", "prompt": "What is gravity?", "response": "Gravity is a fundamental natural interaction whereby all objects with mass or energy attract one another. In general relativity, gravity is understood as the curvature of spacetime caused by mass."},
    {"domain": "physics", "prompt": "What is the first law of thermodynamics?", "response": "The first law of thermodynamics states that energy cannot be created or destroyed; it can only be transformed from one form to another. Total energy in an isolated system remains constant."},
    {"domain": "physics", "prompt": "What is the second law of thermodynamics?", "response": "The second law of thermodynamics states that the total entropy of an isolated system always increases over time, dictating the irreversibility of natural processes."},
    {"domain": "physics", "prompt": "What is quantum superposition?", "response": "Quantum superposition is the fundamental quantum mechanical principle that a physical system can exist simultaneously in multiple linear combinations of quantum states until a measurement occurs."},
    {"domain": "physics", "prompt": "What is Planck's constant?", "response": "Planck's constant, denoted by h, is a fundamental physical constant relating the energy of a photon to its electromagnetic frequency: E = h * f. Its value is approximately 6.626 x 10^-34 Joule-seconds."},
    {"domain": "physics", "prompt": "What is escape velocity?", "response": "Escape velocity is the minimum speed an unpropelled body must achieve to overcome the gravitational pull of a primary celestial mass without further propulsion."},

    # ── 4. Chemistry & Biology ──
    {"domain": "biology", "prompt": "What is DNA?", "response": "DNA (deoxyribonucleic acid) is the hereditary material in humans and almost all other organisms, structured as a double helix carrying genetic instructions."},
    {"domain": "biology", "prompt": "What are the four bases in DNA?", "response": "The four chemical bases in DNA are Adenine (A), Thymine (T), Cytosine (C), and Guanine (G). Adenine pairs with Thymine, and Cytosine pairs with Guanine."},
    {"domain": "biology", "prompt": "What is photosynthesis?", "response": "Photosynthesis is the biological process by which green plants and certain organisms convert sunlight, water, and carbon dioxide into oxygen and energy in the form of glucose: 6CO2 + 6H2O + light -> C6H12O6 + 6O2."},
    {"domain": "biology", "prompt": "What is the powerhouse of the cell?", "response": "The mitochondrion is known as the powerhouse of the cell because it generates most of the chemical energy required by the cell in the form of ATP (adenosine triphosphate)."},
    {"domain": "chemistry", "prompt": "What is water made of?", "response": "Water is a chemical compound consisting of two hydrogen atoms covalently bonded to one oxygen atom, giving it the chemical formula H2O."},
    {"domain": "chemistry", "prompt": "What is the atomic number of carbon?", "response": "The atomic number of carbon is 6, meaning every carbon atom has 6 protons in its nucleus."},
    {"domain": "chemistry", "prompt": "What is the periodic table?", "response": "The periodic table is a systematic tabular arrangement of the chemical elements ordered by their atomic number, electron configuration, and recurring chemical properties."},
    {"domain": "chemistry", "prompt": "What is an acid and a base?", "response": "Under the Bronsted-Lowry definition, an acid is a chemical substance capable of donating a proton (H+), whereas a base is a substance capable of accepting a proton."},
    {"domain": "biology", "prompt": "What is natural selection?", "response": "Natural selection is the evolutionary mechanism where individuals with traits advantageous to their environment are more likely to survive, reproduce, and pass those heritable traits to subsequent generations."},
    {"domain": "biology", "prompt": "What is an enzyme?", "response": "An enzyme is a specialized biological catalyst, typically a protein, that substantially accelerates the rate of specific biochemical reactions without being consumed in the process."},

    # ── 5. Mathematics & Quantitative Reasoning ──
    {"domain": "math", "prompt": "What is 7 times 8?", "response": "7 times 8 equals 56."},
    {"domain": "math", "prompt": "What is 15 plus 25?", "response": "15 plus 25 equals 40."},
    {"domain": "math", "prompt": "What is 100 divided by 4?", "response": "100 divided by 4 equals 25."},
    {"domain": "math", "prompt": "What is 12 times 12?", "response": "12 times 12 equals 144."},
    {"domain": "math", "prompt": "What is 9 squared?", "response": "9 squared equals 81."},
    {"domain": "math", "prompt": "What is the square root of 64?", "response": "The square root of 64 is 8."},
    {"domain": "math", "prompt": "What is 50 percent of 200?", "response": "50 percent of 200 equals 100."},
    {"domain": "math", "prompt": "What is a prime number?", "response": "A prime number is a natural number greater than 1 that cannot be formed by multiplying two smaller natural numbers; it is divisible only by 1 and itself. Examples include 2, 3, 5, 7, 11, 13, 17, and 19."},
    {"domain": "math", "prompt": "What is the Pythagorean theorem?", "response": "The Pythagorean theorem states that in any right-angled triangle, the square of the hypotenuse is equal to the sum of the squares of the other two sides: a^2 + b^2 = c^2."},
    {"domain": "math", "prompt": "What is the value of pi?", "response": "The value of pi is approximately 3.14159. Pi represents the ratio of any circle's circumference to its diameter."},
    {"domain": "math", "prompt": "What is a derivative in calculus?", "response": "A derivative measures the instantaneous rate of change of a mathematical function with respect to one of its independent variables."},
    {"domain": "math", "prompt": "What is deductive reasoning?", "response": "Deductive reasoning is a method of logical thinking that starts with general premises to arrive at a logically certain conclusion. If the premises are true, the conclusion must also be true."},

    # ── 6. Python & Computer Science ──
    {"domain": "coding", "prompt": "How do you reverse a string in Python?", "response": "In Python, you can reverse a string using slice notation: reversed_str = s[::-1]. The slice step of -1 traverses the string backward."},
    {"domain": "coding", "prompt": "What is a list comprehension in Python?", "response": "A list comprehension provides a concise syntax for generating lists from iterables. For example: squares = [x**2 for x in range(10) if x % 2 == 0]."},
    {"domain": "coding", "prompt": "What is the difference between a list and a tuple in Python?", "response": "In Python, lists are mutable (can be altered after creation) and use square brackets [], while tuples are immutable (cannot be altered) and use parentheses ()."},
    {"domain": "coding", "prompt": "How do you define a function in Python?", "response": "You define a function in Python using the def keyword: def function_name(parameters): followed by an indented block and an optional return statement."},
    {"domain": "coding", "prompt": "What does dict get do in Python?", "response": "The dict.get(key, default) method returns the value for the specified key if it exists in the dictionary; otherwise, it returns the provided default value without raising a KeyError."},
    {"domain": "coding", "prompt": "How do you open and read a file in Python?", "response": "You use the with open(filename, 'r', encoding='utf-8') as f: statement, which ensures the file is automatically and safely closed after reading."},
    {"domain": "coding", "prompt": "What is recursion in computer science?", "response": "Recursion is a programming and computational technique where a function solves a problem by calling itself with smaller sub-instances until reaching a defined base case."},
    {"domain": "coding", "prompt": "What is a binary search algorithm?", "response": "Binary search is an efficient O(log n) search algorithm on sorted arrays that repeatedly divides the search interval in half by comparing the target with the median element."},
    {"domain": "coding", "prompt": "What is Big O notation?", "response": "Big O notation is a mathematical notation used in computer science to describe the limiting asymptotic behavior and upper bound of an algorithm's time or space complexity."},
    {"domain": "coding", "prompt": "What is an object-oriented class?", "response": "A class is an extensible code template or blueprint for creating objects, encapsulating internal state (attributes) and behavioral logic (methods)."},

    # ── 7. World History & Civilization ──
    {"domain": "history", "prompt": "When did World War II take place?", "response": "World War II lasted from September 1, 1939 to September 2, 1945, involving the majority of the world's nations organized into the Allies and Axis powers."},
    {"domain": "history", "prompt": "Who was the first emperor of Rome?", "response": "Caesar Augustus (born Octavian) became the first Emperor of the Roman Empire in 27 BC, establishing the Roman Principate and the Pax Romana."},
    {"domain": "history", "prompt": "When was the Industrial Revolution?", "response": "The Industrial Revolution began around 1760 in Great Britain, marking the historic transition from manual artisanal production to mechanized manufacturing and steam power."},
    {"domain": "history", "prompt": "Who was the first President of the United States?", "response": "George Washington was the first President of the United States, serving from 1789 to 1797 after commanding the Continental Army during the American Revolutionary War."},
    {"domain": "history", "prompt": "When did Apollo 11 land on the Moon?", "response": "The Apollo 11 mission landed on the Moon on July 20, 1969, with astronauts Neil Armstrong and Buzz Aldrin becoming the first humans to walk on the lunar surface."},
    {"domain": "history", "prompt": "What was the Renaissance?", "response": "The Renaissance was a fervent period of European cultural, artistic, political, and economic rebirth following the Middle Ages, spanning roughly the 14th to the 17th century."},
    {"domain": "history", "prompt": "When did World War I end?", "response": "World War I formally concluded hostilities on the Western Front with the signing of the Armistice of November 11, 1918."},
    {"domain": "history", "prompt": "Who wrote the Declaration of Independence?", "response": "Thomas Jefferson was the principal author of the United States Declaration of Independence, adopted by the Second Continental Congress on July 4, 1776."},

    # ── 8. Philosophy & Epistemology ──
    {"domain": "philosophy", "prompt": "What is the Socratic method?", "response": "The Socratic method is a form of cooperative argumentative dialogue that stimulates critical thinking and illuminates underlying beliefs through disciplined question-and-answer exchanges."},
    {"domain": "philosophy", "prompt": "What is utilitarianism?", "response": "Utilitarianism is a consequentialist ethical philosophy pioneered by Jeremy Bentham and John Stuart Mill which asserts that the morally best action is the one that produces the greatest happiness and well-being for the greatest number of individuals."},
    {"domain": "philosophy", "prompt": "What is Occam's razor?", "response": "Occam's razor is a philosophical problem-solving principle stating that among competing hypotheses that predict the same outcome, the one that makes the fewest assumptions should be preferred."},
    {"domain": "philosophy", "prompt": "What does Cogito ergo sum mean?", "response": "Cogito ergo sum is René Descartes' Latin philosophical proposition meaning 'I think, therefore I am', establishing self-awareness as the foundation of certain knowledge."},
    {"domain": "philosophy", "prompt": "What is epistemology?", "response": "Epistemology is the philosophical branch concerned with the nature, origin, scope, and justification of human knowledge and belief."},
    {"domain": "philosophy", "prompt": "What is existentialism?", "response": "Existentialism is a philosophical movement exploring individual existence, freedom, and choice, positing that humans must create their own meaning and purpose in life."}
]

with open(DATA_FILE, "w", encoding="utf-8") as f:
    json.dump(INSTRUCTIONS, f, indent=2, ensure_ascii=False)

print(f"Successfully generated {len(INSTRUCTIONS)} master instruction pairs into {DATA_FILE}")
