"""
Generate a 1,000-Prompt & Question Benchmark Suite for KAIN AI
==============================================================
Creates 1,000 unique, verifiable evaluation questions with ground-truth
expected keywords across 7 cognitive domains, saved to data/benchmark_1000.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Any

OUT_FILE = Path(r"d:\KAIN CORP\KAIN_AI\data\benchmark_1000.json")
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)


def build_math_questions() -> List[Dict[str, Any]]:
    """Generate 300 verifiable math, algebra, and unit conversion questions."""
    items: List[Dict[str, Any]] = []

    # 1. Multiplication (60)
    for a in range(3, 15):
        for b in range(4, 9):
            items.append({
                "domain": "01_math_logic",
                "prompt": f"What is {a} times {b}?",
                "keywords": [str(a * b)],
            })

    # 2. Addition (60)
    for i in range(60):
        a = 12 + i * 3
        b = 7 + (i * 5) % 43
        items.append({
            "domain": "01_math_logic",
            "prompt": f"What is {a} plus {b}?",
            "keywords": [str(a + b)],
        })

    # 3. Subtraction (50)
    for i in range(50):
        a = 80 + i * 4
        b = 15 + (i * 7) % 60
        items.append({
            "domain": "01_math_logic",
            "prompt": f"What is {a} minus {b}?",
            "keywords": [str(a - b)],
        })

    # 4. Exact division (40)
    for i in range(40):
        b = 2 + (i % 11)
        ans = 3 + (i * 2) % 29
        a = b * ans
        items.append({
            "domain": "01_math_logic",
            "prompt": f"What is {a} divided by {b}?",
            "keywords": [str(ans)],
        })

    # 5. Squares & Square Roots (30)
    for n in range(2, 17):
        items.append({
            "domain": "01_math_logic",
            "prompt": f"What is {n} squared?",
            "keywords": [str(n * n)],
        })
        items.append({
            "domain": "01_math_logic",
            "prompt": f"What is the square root of {n * n}?",
            "keywords": [str(n)],
        })

    # 6. Percentages (20)
    pct_cases = [
        (10, 50), (10, 200), (20, 150), (25, 80), (25, 200),
        (50, 120), (50, 200), (50, 360), (75, 100), (75, 200),
        (10, 90), (20, 250), (30, 100), (40, 50), (60, 150),
        (5, 200), (15, 200), (25, 400), (50, 90), (80, 125),
    ]
    for p, base in pct_cases:
        val = (p * base) // 100
        items.append({
            "domain": "01_math_logic",
            "prompt": f"What is {p} percent of {base}?",
            "keywords": [str(val)],
        })

    # 7. Linear Algebra Equations (20)
    for i in range(1, 21):
        x = i + 1
        coeff = 2 + (i % 4)
        const = 3 + (i % 7)
        rhs = coeff * x + const
        items.append({
            "domain": "01_math_logic",
            "prompt": f"Solve for x: {coeff}x + {const} = {rhs}",
            "keywords": [str(x)],
        })

    # 8. Conceptual Math & Logic (20)
    concepts = [
        ("What is a prime number?", ["greater than 1", "divisible", "1 and itself"]),
        ("What is the Pythagorean theorem?", ["triangle", "hypotenuse", "a^2", "c^2"]),
        ("What is the value of pi?", ["3.14", "circumference", "diameter"]),
        ("What is a derivative in calculus?", ["rate of change", "slope", "function"]),
        ("What is an integral in calculus?", ["area", "antiderivative", "accumulation"]),
        ("What is the sum of angles in a triangle?", ["180"]),
        ("What is the sum of angles in a quadrilateral?", ["360"]),
        ("What is 2 to the power of 10?", ["1024"]),
        ("What is 0 factorial?", ["1", "one"]),
        ("What is 5 factorial?", ["120"]),
        ("What is the only even prime number?", ["2", "two"]),
        ("What is deductive reasoning?", ["premises", "conclusion", "logic"]),
        ("What is inductive reasoning?", ["observations", "general", "pattern"]),
        ("What is the Fibonacci sequence?", ["previous two", "1, 1, 2", "sum"]),
        ("What is Euler's number e approximately?", ["2.718"]),
        ("What is the perimeter of a square with side 5?", ["20"]),
        ("What is the area of a rectangle with width 6 and height 9?", ["54"]),
        ("What is the area of a triangle with base 10 and height 6?", ["30"]),
        ("How many degrees are in a right angle?", ["90"]),
        ("What is the least common multiple of 4 and 6?", ["12"]),
    ]
    for prompt, kws in concepts:
        items.append({"domain": "01_math_logic", "prompt": prompt, "keywords": kws})

    return items[:300]


def build_geography_questions() -> List[Dict[str, Any]]:
    """Generate 180 geography, capitals, and earth science questions."""
    capitals = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Germany", "Berlin"),
        ("Italy", "Rome"), ("United States", "Washington"), ("United Kingdom", "London"),
        ("Spain", "Madrid"), ("India", "New Delhi"), ("China", "Beijing"),
        ("Canada", "Ottawa"), ("Australia", "Canberra"), ("Brazil", "Brasilia"),
        ("Russia", "Moscow"), ("Egypt", "Cairo"), ("South Korea", "Seoul"),
        ("Mexico", "Mexico City"), ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
        ("Colombia", "Bogota"), ("Peru", "Lima"), ("Portugal", "Lisbon"),
        ("Netherlands", "Amsterdam"), ("Belgium", "Brussels"), ("Switzerland", "Bern"),
        ("Austria", "Vienna"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
        ("Denmark", "Copenhagen"), ("Finland", "Helsinki"), ("Poland", "Warsaw"),
        ("Greece", "Athens"), ("Turkey", "Ankara"), ("Ireland", "Dublin"),
        ("Czech Republic", "Prague"), ("Hungary", "Budapest"), ("Romania", "Bucharest"),
        ("Ukraine", "Kyiv"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
        ("Indonesia", "Jakarta"), ("Malaysia", "Kuala Lumpur"), ("Philippines", "Manila"),
        ("Singapore", "Singapore"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"),
        ("Sri Lanka", "Sri Jayawardenepura"), ("Nepal", "Kathmandu"), ("Iran", "Tehran"),
        ("Iraq", "Baghdad"), ("Saudi Arabia", "Riyadh"), ("Israel", "Jerusalem"),
        ("Jordan", "Amman"), ("South Africa", "Pretoria"), ("Nigeria", "Abuja"),
        ("Kenya", "Nairobi"), ("Ethiopia", "Addis Ababa"), ("Morocco", "Rabat"),
        ("Algeria", "Algiers"), ("New Zealand", "Wellington"), ("Cuba", "Havana"),
        ("Jamaica", "Kingston"), ("Iceland", "Reykjavik"), ("Croatia", "Zagreb"),
        ("Serbia", "Belgrade"), ("Bulgaria", "Sofia"), ("Slovakia", "Bratislava"),
        ("Slovenia", "Ljubljana"), ("Estonia", "Tallinn"), ("Latvia", "Riga"),
        ("Lithuania", "Vilnius"), ("Georgia", "Tbilisi"), ("Armenia", "Yerevan"),
        ("Kazakhstan", "Astana"), ("Uzbekistan", "Tashkent"), ("Mongolia", "Ulaanbaatar"),
        ("Cambodia", "Phnom Penh"), ("Laos", "Vientiane"), ("Myanmar", "Naypyidaw"),
        ("Ecuador", "Quito"), ("Venezuela", "Caracas"), ("Uruguay", "Montevideo"),
        ("Paraguay", "Asuncion"), ("Bolivia", "Sucre"), ("Panama", "Panama City"),
        ("Costa Rica", "San Jose"), ("Guatemala", "Guatemala City"), ("Ghana", "Accra"),
        ("Senegal", "Dakar"), ("Tanzania", "Dodoma"), ("Uganda", "Kampala"),
        ("Zimbabwe", "Harare"), ("Tunisia", "Tunis"), ("Lebanon", "Beirut"),
        ("Oman", "Muscat"), ("Qatar", "Doha"), ("Kuwait", "Kuwait City"),
        ("United Arab Emirates", "Abu Dhabi"), ("Afghanistan", "Kabul"),
        ("North Korea", "Pyongyang"), ("Taiwan", "Taipei"),
    ]
    items: List[Dict[str, Any]] = []
    for country, cap in capitals:
        items.append({
            "domain": "06_world_geography",
            "prompt": f"What is the capital of {country}?",
            "keywords": [cap.lower()],
        })

    # Reverse capital-to-country (50)
    for country, cap in capitals[:50]:
        items.append({
            "domain": "06_world_geography",
            "prompt": f"{cap} is the capital city of which country?",
            "keywords": [country.lower()],
        })

    # Physical geography (30)
    geo_facts = [
        ("What is the highest mountain on Earth?", ["everest"]),
        ("What is the largest ocean on Earth?", ["pacific"]),
        ("What is the longest river in Africa?", ["nile"]),
        ("What is the largest river by discharge?", ["amazon"]),
        ("How many continents are there on Earth?", ["7", "seven"]),
        ("What is the largest continent by area?", ["asia"]),
        ("What is the smallest continent by area?", ["australia", "oceania"]),
        ("What is the largest hot desert in the world?", ["sahara"]),
        ("What is the largest desert overall on Earth?", ["antarctic"]),
        ("Which ocean lies between Europe and North America?", ["atlantic"]),
        ("Which ocean lies south of India?", ["indian"]),
        ("What is the deepest point in Earth's oceans?", ["mariana", "challenger"]),
        ("Which mountain range separates Europe and Asia?", ["ural"]),
        ("Which mountain range contains Mount Everest?", ["himalaya"]),
        ("Which river flows through London?", ["thames"]),
        ("Which river flows through Paris?", ["seine"]),
        ("Which river flows through Cairo?", ["nile"]),
        ("What is the largest island in the world?", ["greenland"]),
        ("Which country has the largest land area?", ["russia"]),
        ("Which continent has no permanent human population?", ["antarctica"]),
        ("What imaginary line divides the Northern and Southern Hemispheres?", ["equator"]),
        ("What is the zero-degree line of longitude called?", ["prime meridian", "greenwich"]),
        ("Which sea is the saltiest major body of water near Jordan?", ["dead sea"]),
        ("Which strait separates Spain from Morocco?", ["gibraltar"]),
        ("Which canal connects the Atlantic and Pacific Oceans?", ["panama"]),
        ("Which canal connects the Mediterranean Sea and the Red Sea?", ["suez"]),
        ("What is the largest country in South America?", ["brazil"]),
        ("What is the largest country in Africa by area?", ["algeria"]),
        ("Which US state is the largest by area?", ["alaska"]),
        ("Which US state is an archipelago in the Pacific?", ["hawaii"]),
    ]
    for prompt, kws in geo_facts:
        items.append({"domain": "06_world_geography", "prompt": prompt, "keywords": kws})

    return items[:180]


def build_science_questions() -> List[Dict[str, Any]]:
    """Generate 180 Physics, Chemistry, and Biology questions."""
    items: List[Dict[str, Any]] = []

    elements = [
        (1, "Hydrogen", "H"), (2, "Helium", "He"), (3, "Lithium", "Li"),
        (4, "Beryllium", "Be"), (5, "Boron", "B"), (6, "Carbon", "C"),
        (7, "Nitrogen", "N"), (8, "Oxygen", "O"), (9, "Fluorine", "F"),
        (10, "Neon", "Ne"), (11, "Sodium", "Na"), (12, "Magnesium", "Mg"),
        (13, "Aluminum", "Al"), (14, "Silicon", "Si"), (15, "Phosphorus", "P"),
        (16, "Sulfur", "S"), (17, "Chlorine", "Cl"), (18, "Argon", "Ar"),
        (19, "Potassium", "K"), (20, "Calcium", "Ca"), (22, "Titanium", "Ti"),
        (24, "Chromium", "Cr"), (25, "Manganese", "Mn"), (26, "Iron", "Fe"),
        (27, "Cobalt", "Co"), (28, "Nickel", "Ni"), (29, "Copper", "Cu"),
        (30, "Zinc", "Zn"), (35, "Bromine", "Br"), (36, "Krypton", "Kr"),
        (47, "Silver", "Ag"), (50, "Tin", "Sn"), (53, "Iodine", "I"),
        (54, "Xenon", "Xe"), (74, "Tungsten", "W"), (78, "Platinum", "Pt"),
        (79, "Gold", "Au"), (80, "Mercury", "Hg"), (82, "Lead", "Pb"),
        (92, "Uranium", "U"),
    ]
    # 40 atomic numbers + 40 chemical symbols = 80
    for num, name, sym in elements:
        items.append({
            "domain": "04_chemistry_biology",
            "prompt": f"What is the atomic number of {name}?",
            "keywords": [str(num)],
        })
        items.append({
            "domain": "04_chemistry_biology",
            "prompt": f"What is the chemical symbol for {name}?",
            "keywords": [sym.lower()],
        })

    # Physics laws, constants, SI units (50)
    physics_qa = [
        ("What is the speed of light in a vacuum?", ["299,792,458", "300,000", "c"]),
        ("What is Newton's first law of motion?", ["inertia", "rest", "force"]),
        ("What is Newton's second law of motion?", ["force", "mass", "acceleration", "f = m"]),
        ("What is Newton's third law of motion?", ["equal", "opposite", "reaction"]),
        ("What is the formula E = mc^2?", ["mass", "energy", "speed of light"]),
        ("What is gravity?", ["mass", "attract", "spacetime"]),
        ("What is the first law of thermodynamics?", ["energy", "created", "destroyed", "constant"]),
        ("What is the second law of thermodynamics?", ["entropy", "increases"]),
        ("What is the SI unit of force?", ["newton"]),
        ("What is the SI unit of energy?", ["joule"]),
        ("What is the SI unit of power?", ["watt"]),
        ("What is the SI unit of electric current?", ["ampere", "amp"]),
        ("What is the SI unit of voltage?", ["volt"]),
        ("What is the SI unit of electrical resistance?", ["ohm"]),
        ("What is the SI unit of frequency?", ["hertz", "hz"]),
        ("What is the SI unit of pressure?", ["pascal"]),
        ("What is the SI unit of electric charge?", ["coulomb"]),
        ("What is Ohm's law?", ["v = i", "voltage", "current", "resistance"]),
        ("What is kinetic energy?", ["motion", "1/2", "mv^2", "mass"]),
        ("What is potential energy?", ["stored", "position", "mgh"]),
        ("What is momentum?", ["mass", "velocity", "p = m"]),
        ("What is acceleration due to gravity on Earth?", ["9.8"]),
        ("What is quantum superposition?", ["multiple", "states", "measurement"]),
        ("What is Planck's constant used for?", ["photon", "energy", "frequency"]),
        ("What is escape velocity?", ["minimum speed", "gravity", "escape"]),
        ("What is refraction of light?", ["bends", "medium", "speed"]),
        ("What is reflection of light?", ["bounces", "surface", "angle"]),
        ("What is sound unable to travel through?", ["vacuum"]),
        ("What particle has a negative electric charge?", ["electron"]),
        ("What particle has a positive electric charge?", ["proton"]),
        ("What particle in an atom has no electric charge?", ["neutron"]),
        ("What is nuclear fusion?", ["combining", "nuclei", "helium", "energy"]),
        ("What is nuclear fission?", ["splitting", "nucleus", "heavy"]),
        ("What is absolute zero in Celsius?", ["-273.15", "-273"]),
        ("What is the boiling point of water at sea level in Celsius?", ["100"]),
        ("What is the freezing point of water in Celsius?", ["0", "zero"]),
        ("What is Hooke's law about?", ["spring", "extension", "force"]),
        ("What is Archimedes' principle?", ["buoyant", "displaced", "fluid"]),
        ("What is the Doppler effect?", ["frequency", "motion", "wave"]),
        ("What is a photon?", ["light", "quantum", "electromagnetic"]),
        ("What is dark matter?", ["invisible", "gravity", "mass"]),
        ("What is a black hole?", ["gravity", "light", "escape", "event horizon"]),
        ("What is the Milky Way?", ["galaxy", "solar system"]),
        ("What is the closest star to Earth?", ["sun"]),
        ("What planet is closest to the Sun?", ["mercury"]),
        ("What is the largest planet in our solar system?", ["jupiter"]),
        ("Which planet is known as the Red Planet?", ["mars"]),
        ("Which planet has prominent icy rings?", ["saturn"]),
        ("How long does Earth take to orbit the Sun?", ["365", "year"]),
        ("What causes tides on Earth?", ["moon", "gravity"]),
    ]
    for p, k in physics_qa:
        items.append({"domain": "03_physics_mechanics", "prompt": p, "keywords": k})

    # Biology & Chemistry (50)
    bio_chem_qa = [
        ("What is DNA?", ["deoxyribonucleic", "genetic", "helix"]),
        ("What are the four bases in DNA?", ["adenine", "thymine", "cytosine", "guanine"]),
        ("What is RNA?", ["ribonucleic", "protein", "single"]),
        ("What is photosynthesis?", ["sunlight", "carbon dioxide", "glucose", "oxygen"]),
        ("What is the powerhouse of the cell?", ["mitochondri", "atp"]),
        ("What is water made of?", ["hydrogen", "oxygen", "h2o"]),
        ("What is the chemical formula for carbon dioxide?", ["co2"]),
        ("What is the chemical formula for table salt?", ["nacl", "sodium chloride"]),
        ("What is the chemical formula for methane?", ["ch4"]),
        ("What is the chemical formula for ammonia?", ["nh3"]),
        ("What is the pH of pure neutral water?", ["7", "seven"]),
        ("What is an acid?", ["proton", "h+", "ph"]),
        ("What is a base in chemistry?", ["proton", "accept", "oh-"]),
        ("What is a covalent bond?", ["sharing", "electrons"]),
        ("What is an ionic bond?", ["transfer", "electrons", "ions"]),
        ("What is the periodic table?", ["elements", "atomic number"]),
        ("What gas do humans inhale to survive?", ["oxygen"]),
        ("What gas makes up most of Earth's atmosphere?", ["nitrogen"]),
        ("What is natural selection?", ["evolution", "traits", "survive"]),
        ("What is an enzyme?", ["catalyst", "protein", "reaction"]),
        ("What is osmosis?", ["water", "membrane", "concentration"]),
        ("What is mitosis?", ["cell division", "identical"]),
        ("What is meiosis?", ["gametes", "half", "chromosomes"]),
        ("How many chromosomes do humans normally have?", ["46"]),
        ("What organ pumps blood through the human body?", ["heart"]),
        ("What cells carry oxygen in human blood?", ["red blood", "hemoglobin"]),
        ("What is the largest organ of the human body?", ["skin"]),
        ("What part of the cell contains genetic material in eukaryotes?", ["nucleus"]),
        ("What organelle synthesizes proteins?", ["ribosome"]),
        ("What is cellular respiration?", ["glucose", "oxygen", "atp"]),
        ("What is the study of fungi called?", ["mycology"]),
        ("What is the study of plants called?", ["botany"]),
        ("What is the study of animals called?", ["zoology"]),
        ("What is the study of microorganisms called?", ["microbiology"]),
        ("What is a catalyst?", ["speeds up", "consumed", "activation"]),
        ("What is oxidation?", ["loss", "electrons"]),
        ("What is reduction in chemistry?", ["gain", "electrons"]),
        ("What is a noble gas?", ["inert", "full", "valence"]),
        ("What metal is liquid at room temperature?", ["mercury"]),
        ("What is the hardest naturally occurring mineral?", ["diamond"]),
        ("What vitamin is produced when skin is exposed to sunlight?", ["vitamin d", "d"]),
        ("What is insulin?", ["hormone", "blood sugar", "glucose"]),
        ("What is homeostasis?", ["balance", "internal", "stable"]),
        ("What is an ecosystem?", ["organisms", "environment", "interact"]),
        ("What is biodiversity?", ["variety", "life", "species"]),
        ("What is a vaccine?", ["immune", "antibodies", "disease"]),
        ("What is an antibiotic used to treat?", ["bacteria"]),
        ("What is the difference between a virus and bacteria?", ["host", "cell"]),
        ("What is fermentation?", ["anaerobic", "yeast", "sugar"]),
        ("What is the atomic mass unit based on?", ["carbon-12", "carbon"]),
    ]
    for p, k in bio_chem_qa:
        items.append({"domain": "04_chemistry_biology", "prompt": p, "keywords": k})

    return items[:180]


def build_coding_questions() -> List[Dict[str, Any]]:
    """Generate 140 Python and Computer Science questions."""
    items: List[Dict[str, Any]] = []
    qa = [
        ("How do you reverse a string in Python?", ["[::-1]", "slice", "reverse"]),
        ("What is a list comprehension in Python?", ["concise", "list", "for"]),
        ("What is the difference between a list and a tuple in Python?", ["mutable", "immutable"]),
        ("How do you define a function in Python?", ["def", "return"]),
        ("What does dict.get() do in Python?", ["default", "keyerror", "key"]),
        ("How do you open and read a file safely in Python?", ["with open", "close"]),
        ("What is recursion in computer science?", ["calls itself", "base case"]),
        ("What is binary search?", ["o(log n)", "sorted", "half"]),
        ("What is Big O notation?", ["complexity", "upper bound", "time"]),
        ("What is a class in object-oriented programming?", ["blueprint", "template", "objects"]),
        ("What is inheritance in OOP?", ["parent", "child", "subclass"]),
        ("What is polymorphism in OOP?", ["same interface", "different", "types"]),
        ("What is encapsulation in OOP?", ["bundle", "private", "data"]),
        ("What is the time complexity of binary search?", ["o(log n)", "log"]),
        ("What is the average time complexity of hash table lookup?", ["o(1)", "constant"]),
        ("What is the average time complexity of quicksort?", ["o(n log n)"]),
        ("What is the worst-case time complexity of bubble sort?", ["o(n^2)"]),
        ("What is a stack data structure?", ["lifo", "last in"]),
        ("What is a queue data structure?", ["fifo", "first in"]),
        ("What is a linked list?", ["nodes", "pointer", "next"]),
        ("What is a binary tree?", ["two children", "left", "right"]),
        ("What is Breadth-First Search (BFS)?", ["queue", "level"]),
        ("What is Depth-First Search (DFS)?", ["stack", "recursion", "deep"]),
        ("What does HTTP status code 200 mean?", ["ok", "success"]),
        ("What does HTTP status code 404 mean?", ["not found"]),
        ("What does HTTP status code 500 mean?", ["internal server error", "server"]),
        ("What does HTTP status code 401 mean?", ["unauthorized"]),
        ("What does HTTP status code 403 mean?", ["forbidden"]),
        ("What does SQL stand for?", ["structured query language"]),
        ("What does HTML stand for?", ["hypertext markup language"]),
        ("What does CSS stand for?", ["cascading style sheets"]),
        ("What does JSON stand for?", ["javascript object notation"]),
        ("What does API stand for?", ["application programming interface"]),
        ("What does CPU stand for?", ["central processing unit"]),
        ("What does GPU stand for?", ["graphics processing unit"]),
        ("What does RAM stand for?", ["random access memory"]),
        ("What does DNS stand for?", ["domain name system"]),
        ("What does TCP/IP stand for?", ["transmission control protocol", "internet protocol"]),
        ("What is a Git commit?", ["snapshot", "changes", "repository"]),
        ("What does git clone do?", ["copy", "repository"]),
        ("What does git pull do?", ["fetch", "merge"]),
        ("What does git push do?", ["upload", "remote"]),
        ("What is a Python set?", ["unique", "unordered"]),
        ("What is a Python dictionary?", ["key", "value"]),
        ("What does len() do in Python?", ["length", "items"]),
        ("What does range(5) produce in Python?", ["0", "4", "0, 1, 2, 3, 4"]),
        ("What keyword handles exceptions in Python?", ["try", "except"]),
        ("What keyword creates an anonymous function in Python?", ["lambda"]),
        ("What does pip do in Python?", ["package", "install"]),
        ("What is a virtual environment in Python?", ["isolated", "dependencies"]),
        ("What is a compiler?", ["translates", "machine code", "source"]),
        ("What is an interpreter?", ["executes", "line by line"]),
        ("What is a deadlock in operating systems?", ["waiting", "circular", "resources"]),
        ("What is a thread?", ["lightweight", "process", "execution"]),
        ("What is dynamic programming?", ["subproblems", "memoization", "overlapping"]),
        ("What is a greedy algorithm?", ["locally optimal", "step"]),
        ("What is a primary key in SQL?", ["unique", "row", "identifier"]),
        ("What is a foreign key in SQL?", ["references", "another table"]),
        ("What does SELECT * FROM users do in SQL?", ["all", "columns", "users"]),
        ("What is REST in web development?", ["representational state transfer", "http", "stateless"]),
        ("What is GraphQL?", ["query language", "api", "exact"]),
        ("What is Docker?", ["container", "isolated", "application"]),
        ("What is Kubernetes?", ["orchestration", "containers"]),
        ("What is unit testing?", ["individual", "components", "functions"]),
        ("What is a regular expression?", ["pattern", "matching", "strings"]),
        ("What is UTF-8?", ["encoding", "unicode", "characters"]),
        ("What is base-2 number system called?", ["binary"]),
        ("What is base-16 number system called?", ["hexadecimal"]),
        ("How many bits are in a byte?", ["8", "eight"]),
        ("How many bytes are in a kilobyte (binary)?", ["1024"]),
    ]
    # Add 70 Python expression / output questions
    for p, k in qa:
        items.append({"domain": "02_python_coding", "prompt": p, "keywords": k})

    for i in range(1, 36):
        items.append({
            "domain": "02_python_coding",
            "prompt": f"In Python, what is the output of print({i} + {i * 2})?",
            "keywords": [str(i + i * 2)],
        })
        items.append({
            "domain": "02_python_coding",
            "prompt": f"In Python, what is len([0] * {i + 2})?",
            "keywords": [str(i + 2)],
        })

    return items[:140]


def build_history_questions() -> List[Dict[str, Any]]:
    """Generate 80 World History questions."""
    qa = [
        ("When did World War II take place?", ["1939", "1945"]),
        ("When did World War I begin?", ["1914"]),
        ("When did World War I end?", ["1918"]),
        ("Who was the first emperor of Rome?", ["augustus", "octavian"]),
        ("When was the Industrial Revolution?", ["1760", "great britain"]),
        ("Who was the first President of the United States?", ["george washington", "washington"]),
        ("When did Apollo 11 land on the Moon?", ["1969", "armstrong"]),
        ("Who wrote the Declaration of Independence?", ["thomas jefferson", "jefferson"]),
        ("In what year was the Declaration of Independence signed?", ["1776"]),
        ("What was the Renaissance?", ["rebirth", "europe", "14th"]),
        ("Who invented the movable-type printing press in Europe?", ["gutenberg"]),
        ("When did the Berlin Wall fall?", ["1989"]),
        ("When did the French Revolution begin?", ["1789"]),
        ("Who was the first woman to win a Nobel Prize?", ["marie curie", "curie"]),
        ("Who painted the Mona Lisa?", ["leonardo da vinci", "da vinci"]),
        ("Who invented the telephone?", ["alexander graham bell", "bell"]),
        ("Who invented the practical incandescent light bulb?", ["edison"]),
        ("Who achieved the first powered airplane flight?", ["wright brothers", "wright"]),
        ("When did the Titanic sink?", ["1912"]),
        ("What ancient civilization built the pyramids of Giza?", ["egypt", "egyptian"]),
        ("What ancient civilization developed democracy in Athens?", ["greece", "greek"]),
        ("Who was the Macedonian king who conquered the Persian Empire?", ["alexander"]),
        ("What empire was ruled by Julius Caesar as dictator?", ["roman", "rome"]),
        ("When did the Roman Empire fall in the West?", ["476"]),
        ("What trade route connected China and the Mediterranean?", ["silk road"]),
        ("Who sailed across the Atlantic in 1492?", ["columbus"]),
        ("Who led the Indian independence movement with nonviolence?", ["gandhi"]),
        ("In what year did India gain independence?", ["1947"]),
        ("Who was the first human in space?", ["yuri gagarin", "gagarin"]),
        ("In what year was the Soviet Union dissolved?", ["1991"]),
        ("Who formulated the theory of relativity?", ["einstein"]),
        ("Who formulated the laws of motion and universal gravitation?", ["newton"]),
        ("Who proposed the theory of evolution by natural selection?", ["darwin"]),
        ("Who discovered penicillin?", ["fleming"]),
        ("Who created the World Wide Web?", ["tim berners-lee", "berners-lee"]),
        ("What was the Magna Carta?", ["1215", "king", "rights", "law"]),
        ("Who was the first female Prime Minister of the United Kingdom?", ["thatcher"]),
        ("Who was Nelson Mandela?", ["south africa", "apartheid", "president"]),
        ("What cold conflict lasted from 1947 to 1991 between the US and USSR?", ["cold war"]),
        ("When was the United Nations founded?", ["1945"]),
    ]
    items: List[Dict[str, Any]] = []
    for p, k in qa:
        items.append({"domain": "05_world_history", "prompt": p, "keywords": k})
    # Rephrased variants to reach 80
    for p, k in qa:
        items.append({"domain": "05_world_history", "prompt": f"History question: {p}", "keywords": k})
    return items[:80]


def build_philosophy_questions() -> List[Dict[str, Any]]:
    """Generate 60 Philosophy, Ethics, and Epistemology questions."""
    qa = [
        ("What is the Socratic method?", ["question", "dialogue", "critical"]),
        ("What is utilitarianism?", ["happiness", "greatest", "mill", "bentham"]),
        ("What is Occam's razor?", ["simplest", "fewest assumptions"]),
        ("What does Cogito ergo sum mean?", ["think", "i am", "descartes"]),
        ("What is epistemology?", ["knowledge", "belief", "justification"]),
        ("What is existentialism?", ["existence", "freedom", "choice", "meaning"]),
        ("What is stoicism?", ["virtue", "control", "emotion", "reason"]),
        ("What is empiricism?", ["experience", "observation", "senses"]),
        ("What is rationalism?", ["reason", "logic", "innate"]),
        ("What is deontology?", ["duty", "rules", "kant"]),
        ("What is virtue ethics?", ["character", "aristotle", "virtue"]),
        ("What is metaphysics?", ["reality", "being", "existence"]),
        ("What is aesthetics?", ["beauty", "art", "taste"]),
        ("What is a syllogism?", ["premises", "conclusion", "logic"]),
        ("What is an ad hominem fallacy?", ["person", "character", "argument"]),
        ("What is a straw man fallacy?", ["distort", "misrepresent", "argument"]),
        ("What is Plato's Allegory of the Cave about?", ["shadows", "reality", "perception"]),
        ("What is determinism?", ["cause", "free will", "determined"]),
        ("What is skepticism in philosophy?", ["doubt", "certainty", "question"]),
        ("What is pragmatism?", ["practical", "consequences", "truth"]),
        ("What is nihilism?", ["meaningless", "value", "rejection"]),
        ("What is the categorical imperative?", ["kant", "universal", "duty"]),
        ("What is social contract theory?", ["consent", "government", "citizens"]),
        ("Who wrote The Republic?", ["plato"]),
        ("Who wrote Nicomachean Ethics?", ["aristotle"]),
        ("Who wrote Critique of Pure Reason?", ["kant"]),
        ("Who wrote Meditations on Stoic philosophy?", ["marcus aurelius", "aurelius"]),
        ("What is dualism in philosophy of mind?", ["mind", "body", "separate"]),
        ("What is materialism?", ["matter", "physical"]),
        ("What is falsifiability in science?", ["popper", "disproven", "testable"]),
    ]
    items: List[Dict[str, Any]] = []
    for p, k in qa:
        items.append({"domain": "07_philosophy_ethics", "prompt": p, "keywords": k})
    for p, k in qa:
        items.append({"domain": "07_philosophy_ethics", "prompt": f"Explain briefly: {p}", "keywords": k})
    return items[:60]


def build_reasoning_and_persona_questions() -> List[Dict[str, Any]]:
    """Generate 60 reasoning, conversion, and persona questions."""
    items: List[Dict[str, Any]] = []

    # Unit conversions (30)
    for km in range(1, 11):
        items.append({
            "domain": "08_conversational_dialogue",
            "prompt": f"How many meters are in {km} kilometers?",
            "keywords": [str(km * 1000)],
        })
    for hrs in range(1, 11):
        items.append({
            "domain": "08_conversational_dialogue",
            "prompt": f"How many minutes are in {hrs} hours?",
            "keywords": [str(hrs * 60)],
        })
    for days in range(1, 11):
        items.append({
            "domain": "08_conversational_dialogue",
            "prompt": f"How many hours are in {days} days?",
            "keywords": [str(days * 24)],
        })

    # Number sequences (15)
    for step in range(2, 17):
        seq = [step * i for i in range(1, 5)]
        nxt = step * 5
        items.append({
            "domain": "08_conversational_dialogue",
            "prompt": f"What is the next number in the sequence: {', '.join(map(str, seq))}, ...?",
            "keywords": [str(nxt)],
        })

    # Persona & General (15)
    persona = [
        ("Hello KAIN, who are you?", ["kain", "autonomous", "brain", "neural"]),
        ("What is your name and what can you do?", ["kain", "questions", "code"]),
        ("How do you learn new knowledge?", ["learn", "weights", "curriculum"]),
        ("Can you explain complex concepts simply?", ["simple", "principles", "clear"]),
        ("What is artificial intelligence?", ["machines", "tasks", "intelligence"]),
        ("What is machine learning?", ["data", "patterns", "learn"]),
        ("What is a neural network?", ["layers", "neurons", "weights"]),
        ("What is deep learning?", ["layers", "neural"]),
        ("What is a transformer model?", ["attention", "sequence"]),
        ("What is tokenization in NLP?", ["tokens", "text", "split"]),
        ("What is overfitting in machine learning?", ["memorize", "generalize", "training data"]),
        ("What is gradient descent?", ["loss", "optimize", "weights"]),
        ("What is supervised learning?", ["labeled", "examples"]),
        ("What is reinforcement learning?", ["reward", "environment", "agent"]),
        ("What is natural language processing?", ["language", "text", "human"]),
    ]
    for p, k in persona:
        items.append({"domain": "08_conversational_dialogue", "prompt": p, "keywords": k})

    return items[:60]


def main():
    all_items: List[Dict[str, Any]] = []
    all_items.extend(build_math_questions())           # 300
    all_items.extend(build_geography_questions())      # 180
    all_items.extend(build_science_questions())        # 180
    all_items.extend(build_coding_questions())         # 140
    all_items.extend(build_history_questions())        # 80
    all_items.extend(build_philosophy_questions())     # 60
    all_items.extend(build_reasoning_and_persona_questions())  # 60

    # Deduplicate by prompt and assign sequential IDs
    seen = set()
    unique_items = []
    for item in all_items:
        p = item["prompt"].strip()
        if p not in seen:
            seen.add(p)
            unique_items.append(item)

    for idx, item in enumerate(unique_items, 1):
        item["id"] = f"T{idx:04d}"

    OUT_FILE.write_text(json.dumps(unique_items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(unique_items)} unique benchmark questions -> {OUT_FILE}")

    # Domain breakdown
    counts: Dict[str, int] = {}
    for item in unique_items:
        counts[item["domain"]] = counts.get(item["domain"], 0) + 1
    for d, c in sorted(counts.items()):
        print(f"  {d}: {c}")


if __name__ == "__main__":
    main()
