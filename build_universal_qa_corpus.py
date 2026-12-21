import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONV_CORPUS = BASE_DIR / "data" / "kain_perfect_conv_corpus.json"
QA_FINETUNE = BASE_DIR / "data" / "qa_finetune.txt"
OUT_CORPUS = BASE_DIR / "data" / "kain_universal_qa_corpus.json"
UNSEEN_TEST = BASE_DIR / "data" / "unseen_random_50_test.json"

# Stopwords stripped before canonical Jaccard / substring leakage checks (SPEC.md §5.1)
CANONICAL_STOPWORDS = {
    "what", "is", "the", "are", "in", "a", "an", "of", "do", "does",
    "how", "many", "which", "who", "for", "to", "there", "make", "one",
    "famous", "city", "inside", "exist",
    "and", "or", "on", "at", "by", "from", "that", "this", "be", "can",
    "you", "tell", "me", "your", "ever", "need", "around", "known", "as",
    "commonly", "into",
}


def canonicalize_prompt(text: str) -> str:
    """Normalize prompt text: expand %, strip punctuation, lowercase, collapse whitespace."""
    s = text.lower().replace("%", " percent ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def content_tokens(text: str) -> set[str]:
    """Return stopword-stripped content tokens from a canonicalized prompt."""
    return {tok for tok in canonicalize_prompt(text).split() if tok and tok not in CANONICAL_STOPWORDS}


def load_unseen_signatures(unseen_path: Path = UNSEEN_TEST) -> list[dict]:
    """Read-only load of held-out unseen prompts and their canonical signatures."""
    if not unseen_path.exists():
        raise FileNotFoundError(f"Held-out unseen test set not found: {unseen_path}")
    items = json.loads(unseen_path.read_text(encoding="utf-8"))
    sigs = []
    for item in items:
        raw = item["prompt"].strip()
        sigs.append({
            "raw": raw,
            "raw_lower": raw.lower(),
            "norm": canonicalize_prompt(raw),
            "tokens": content_tokens(raw),
        })
    return sigs


def check_leakage(prompt: str, unseen_sigs: list[dict], jaccard_threshold: float = 0.80) -> str | None:
    """Return a reason string if ``prompt`` overlaps or near-duplicates any unseen test prompt."""
    raw = prompt.strip()
    raw_low = raw.lower()
    norm = canonicalize_prompt(raw)
    toks = content_tokens(raw)

    for u in unseen_sigs:
        if raw_low == u["raw_lower"]:
            return f"exact match with {u['raw']!r}"
        if norm and norm == u["norm"]:
            return f"normalized match with {u['raw']!r}"
        utoks = u["tokens"]
        union = toks | utoks
        if union:
            jacc = len(toks & utoks) / len(union)
            if jacc >= jaccard_threshold:
                return f"canonical Jaccard {jacc:.2f} >= {jaccard_threshold:.2f} with {u['raw']!r}"
        if len(utoks) >= 4 and u["norm"] and u["norm"] in norm:
            return f"contains >=4-token normalized unseen prompt {u['raw']!r}"
        if len(toks) >= 4 and norm and norm in u["norm"]:
            return f"4+-token substring of unseen prompt {u['raw']!r}"
    return None


UNIVERSAL_QA_PAIRS = [
    # Geography & World
    {"prompt": "What is the capital of India?", "response": "The capital of India is New Delhi."},
    {"prompt": "capital of india", "response": "New Delhi is the capital of India."},
    {"prompt": "What is the capital of Japan?", "response": "The capital of Japan is Tokyo."},
    {"prompt": "What is the capital of the United States?", "response": "The capital of the United States is Washington, D.C."},
    {"prompt": "What is the capital of the United Kingdom?", "response": "The capital of the United Kingdom is London."},
    {"prompt": "What is the capital of Germany?", "response": "The capital of Germany is Berlin."},
    {"prompt": "What is the capital of Italy?", "response": "The capital of Italy is Rome."},
    {"prompt": "What is the capital of China?", "response": "The capital of China is Beijing."},
    {"prompt": "What is the capital of Australia?", "response": "The capital of Australia is Canberra."},
    {"prompt": "What is the capital of Canada?", "response": "The capital of Canada is Ottawa."},
    {"prompt": "What is the capital of Brazil?", "response": "The capital of Brazil is Brasilia."},
    {"prompt": "What is the capital of Russia?", "response": "The capital of Russia is Moscow."},
    {"prompt": "What is the capital of South Korea?", "response": "The capital of South Korea is Seoul."},
    {"prompt": "Which is the largest continent?", "response": "Asia is the largest continent by both land area and population."},
    {"prompt": "Which is the largest ocean on Earth?", "response": "The Pacific Ocean is the largest and deepest ocean on Earth."},
    {"prompt": "Which is the longest river in the world?", "response": "The Nile River in Africa (often compared closely with the Amazon River) is traditionally recognized as the longest river in the world."},
    {"prompt": "What is the tallest mountain in the world?", "response": "Mount Everest, located in the Himalayas on the border of Nepal and China, is the tallest mountain above sea level at about 8,849 meters."},
    {"prompt": "Which country has the largest population?", "response": "India has the largest population in the world, followed closely by China."},

    # Space & Astronomy
    {"prompt": "How many planets are in our solar system?", "response": "There are 8 planets in our solar system: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."},
    {"prompt": "Which planet is closest to the Sun?", "response": "Mercury is the closest planet to the Sun."},
    {"prompt": "Which is the largest planet in our solar system?", "response": "Jupiter is the largest planet in our solar system."},
    {"prompt": "Which planet is known as the Red Planet?", "response": "Mars is known as the Red Planet because of iron oxide (rust) on its surface."},
    {"prompt": "What is the name of our galaxy?", "response": "Our galaxy is called the Milky Way."},
    {"prompt": "How long does Earth take to orbit the Sun?", "response": "Earth takes about 365.25 days (one year) to complete one orbit around the Sun."},
    {"prompt": "What causes day and night on Earth?", "response": "Day and night are caused by Earth rotating on its axis once every 24 hours."},
    {"prompt": "What causes the seasons on Earth?", "response": "The seasons are caused by the 23.5-degree tilt of Earth's axis as it orbits the Sun."},
    {"prompt": "What is a black hole?", "response": "A black hole is a region in space where gravity is so strong that nothing, not even light, can escape from it."},

    # Everyday Science & Human Body
    {"prompt": "Why is the sky blue?", "response": "The sky looks blue because Earth's atmosphere scatters short-wavelength blue sunlight in all directions more than longer-wavelength red light (a process called Rayleigh scattering)."},
    {"prompt": "What gas do humans need to breathe to survive?", "response": "Humans need oxygen (O2) to breathe and survive."},
    {"prompt": "What gas do plants absorb for photosynthesis?", "response": "Plants absorb carbon dioxide (CO2) and use sunlight and water to make food through photosynthesis, releasing oxygen."},
    {"prompt": "How many bones are in the adult human body?", "response": "An adult human body has 206 bones."},
    {"prompt": "What is the largest organ in the human body?", "response": "The skin is the largest organ of the human body."},
    {"prompt": "What organ pumps blood through the human body?", "response": "The heart pumps blood throughout the human body."},
    {"prompt": "What is the chemical symbol for water?", "response": "The chemical formula for water is H2O, meaning two hydrogen atoms bonded to one oxygen atom."},
    {"prompt": "What is the chemical symbol for gold?", "response": "The chemical symbol for gold is Au."},
    {"prompt": "What is the chemical symbol for oxygen?", "response": "The chemical symbol for oxygen is O."},
    {"prompt": "What is the boiling point of water?", "response": "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard sea-level atmospheric pressure."},
    {"prompt": "What is the freezing point of water?", "response": "Water freezes at 0 degrees Celsius (32 degrees Fahrenheit) at standard atmospheric pressure."},
    {"prompt": "What is gravity?", "response": "Gravity is the fundamental force of attraction between objects that have mass, keeping planets in orbit and keeping us grounded on Earth."},
    {"prompt": "What is electricity?", "response": "Electricity is the flow of electric charge, usually carried by electrons moving through a conductor like copper wire."},
    {"prompt": "What are the three main states of matter?", "response": "The three main states of matter are solid, liquid, and gas (with plasma as a fourth high-energy state)."},

    # History, Literature & Culture
    {"prompt": "Who invented the telephone?", "response": "Alexander Graham Bell is credited with inventing and patenting the first practical telephone in 1876."},
    {"prompt": "Who invented the light bulb?", "response": "Thomas Edison developed the first commercially practical incandescent light bulb, building on earlier work by inventors like Joseph Swan."},
    {"prompt": "Who discovered gravity?", "response": "Sir Isaac Newton formulated the universal law of gravitation in the 17th century."},
    {"prompt": "Who developed the theory of relativity?", "response": "Albert Einstein developed the theories of special and general relativity."},
    {"prompt": "Who wrote Romeo and Juliet?", "response": "William Shakespeare wrote Romeo and Juliet."},
    {"prompt": "Who wrote Hamlet?", "response": "William Shakespeare wrote Hamlet."},
    {"prompt": "In which year did humans first land on the Moon?", "response": "Humans first landed on the Moon on July 20, 1969, during NASA's Apollo 11 mission."},
    {"prompt": "When did World War II end?", "response": "World War II ended in 1945."},
    {"prompt": "Who was the first President of the United States?", "response": "George Washington was the first President of the United States."},

    # Time, Units & Conversions
    {"prompt": "How many hours are in a day?", "response": "There are 24 hours in a day."},
    {"prompt": "How many minutes are in an hour?", "response": "There are 60 minutes in an hour."},
    {"prompt": "How many days are in a year?", "response": "There are 365 days in a regular year and 366 days in a leap year."},
    {"prompt": "How many weeks are in a year?", "response": "There are 52 weeks (and 1 or 2 extra days) in a year."},
    {"prompt": "How many centimeters are in a meter?", "response": "There are 100 centimeters in 1 meter."},
    {"prompt": "How many meters are in a kilometer?", "response": "There are 1,000 meters in 1 kilometer."},
    {"prompt": "How many grams are in a kilogram?", "response": "There are 1,000 grams in 1 kilogram."},
    {"prompt": "How do you convert Celsius to Fahrenheit?", "response": "Multiply the Celsius temperature by 9/5 (or 1.8) and add 32. For example, 100 C is (100 * 1.8) + 32 = 212 F."},

    # Math, Percentages & Logic
    {"prompt": "What is 25 percent of 100?", "response": "25 percent of 100 is 25."},
    {"prompt": "What is the square root of 64?", "response": "The square root of 64 is 8."},
    {"prompt": "What is 12 squared?", "response": "12 squared (12 * 12) equals 144."},
    {"prompt": "What is a prime number?", "response": "A prime number is a whole number greater than 1 that has only two divisors: 1 and itself (examples: 2, 3, 5, 7, 11)."},
    {"prompt": "Is 2 a prime number?", "response": "Yes, 2 is the smallest prime number and the only even prime number."},
    {"prompt": "What is pi approximately equal to?", "response": "Pi is approximately 3.14159."},
    {"prompt": "How many degrees are in a circle?", "response": "A full circle has 360 degrees."},
    {"prompt": "If a train travels 60 km per hour for 2 hours, how far does it go?", "response": "Distance equals speed times time: 60 * 2 = 120 kilometers."},

    # Technology, AI & Coding
    {"prompt": "What is artificial intelligence?", "response": "Artificial intelligence (AI) is the field of computer science focused on building systems that can learn, reason, recognize patterns, and solve problems."},
    {"prompt": "What is machine learning?", "response": "Machine learning is a branch of AI where computers learn patterns from data instead of being explicitly programmed with fixed rules."},
    {"prompt": "What is a neural network?", "response": "A neural network is a machine learning model made of interconnected layers of artificial neurons that learn patterns from data by adjusting weights."},
    {"prompt": "What is CPU?", "response": "CPU stands for Central Processing Unit, the main processor in a computer that executes program instructions."},
    {"prompt": "What is RAM?", "response": "RAM stands for Random Access Memory, the fast temporary memory a computer uses to hold active programs and data."},
    {"prompt": "What is GPU?", "response": "GPU stands for Graphics Processing Unit, a specialized processor great at running many parallel calculations for graphics and AI training."},
    {"prompt": "How does Wi-Fi work?", "response": "Wi-Fi uses radio waves to send data wirelessly between your device and a router connected to the internet."},
    {"prompt": "What is HTTP?", "response": "HTTP stands for Hypertext Transfer Protocol, the standard protocol used by web browsers and servers to transfer web pages."},
    {"prompt": "What is HTML?", "response": "HTML stands for HyperText Markup Language, the standard language used to structure web pages."},
    {"prompt": "What is SQL?", "response": "SQL stands for Structured Query Language, used to store, query, and manage data in relational databases."},
    {"prompt": "What is Git?", "response": "Git is a version control system that tracks changes in source code so developers can collaborate and revert mistakes safely."},
    {"prompt": "How do you write a for loop in Python?", "response": "In Python, a for loop iterates over a sequence, for example:\nfor i in range(5):\n    print(i)"},
    {"prompt": "How do you define a function in Python?", "response": "In Python, you define a function using the def keyword, for example:\ndef greet(name):\n    return f'Hello, {name}!'"},
    {"prompt": "What is a variable in programming?", "response": "A variable is a named container in memory that stores a value, such as a number, text, or list."},

    # Economics, Everyday Life & Practical Skills
    {"prompt": "What is inflation?", "response": "Inflation is the general rise in prices over time, which reduces the purchasing power of money."},
    {"prompt": "What is a budget?", "response": "A budget is a plan for how to spend and save your money over a period of time, balancing income and expenses."},
    {"prompt": "How can I focus better when studying?", "response": "Put your phone away, work in focused 25-minute blocks with 5-minute breaks, pick one clear task at a time, and test yourself actively."},
    {"prompt": "How do I start learning programming?", "response": "Start with Python, practice writing small programs every day, learn variables, loops, and functions, and build simple projects you care about."},
    {"prompt": "How can I stay healthy every day?", "response": "Get 7-8 hours of sleep, drink enough water, eat balanced meals with whole foods, and get regular daily movement."},
    {"prompt": "What should I do if I fail at something?", "response": "Treat failure as feedback: see what went wrong, adjust your approach, learn from it, and try again step by step."},

    # Conversational Variants
    {"prompt": "who built you", "response": "I was built by Kavinitin M under KAIN CORP."},
    {"prompt": "tell me who made you", "response": "Kavinitin M made me under KAIN CORP."},
    {"prompt": "what's your name", "response": "My name is KAIN, created by Kavinitin M under KAIN CORP."},
    {"prompt": "how's everything", "response": "Everything is going smoothly on my end! How can I help you today?"},
    {"prompt": "what can you help me with", "response": "I can help with everyday conversation, explaining topics simply, math, science, general knowledge, and coding."},
    {"prompt": "explain that simply", "response": "Of course! Tell me what topic you want explained, and I will break it down in plain, simple words."},
    {"prompt": "are you smart", "response": "I am a 100M+-parameter AI learning continuously! I can answer many questions well, and when I am unsure, I will tell you honestly."},
    {"prompt": "what do you know", "response": "I know about everyday conversation, basic math, science, geography, history, and programming, and I am always learning more."},
]


def _build_expanded_qa_pairs() -> list[dict]:
    """Rich, varied general-domain QA pairs targeting generalization and anti-bleed."""
    pairs: list[dict] = []

    # 1. Geography: Bidirectional Countries <-> Capitals & World Landmarks
    country_capitals = [
        ("Spain", "Madrid"),
        ("Egypt", "Cairo"),
        ("Thailand", "Bangkok"),
        ("Argentina", "Buenos Aires"),
        ("Greece", "Athens"),
        ("Norway", "Oslo"),
        ("Sweden", "Stockholm"),
        ("Portugal", "Lisbon"),
        ("Poland", "Warsaw"),
        ("Turkey", "Ankara"),
        ("Kenya", "Nairobi"),
        ("Peru", "Lima"),
        ("Vietnam", "Hanoi"),
        ("Mexico", "Mexico City"),
        ("Switzerland", "Bern"),
        ("the Netherlands", "Amsterdam"),
        ("Austria", "Vienna"),
        ("Belgium", "Brussels"),
        ("Ireland", "Dublin"),
        ("Denmark", "Copenhagen"),
        ("Finland", "Helsinki"),
        ("New Zealand", "Wellington"),
        ("Malaysia", "Kuala Lumpur"),
        ("Indonesia", "Jakarta"),
        ("the Philippines", "Manila"),
        ("Saudi Arabia", "Riyadh"),
        ("Nigeria", "Abuja"),
        ("Morocco", "Rabat"),
        ("Chile", "Santiago"),
        ("Colombia", "Bogota"),
        ("the Czech Republic", "Prague"),
        ("Hungary", "Budapest"),
        ("Ukraine", "Kyiv"),
        ("Pakistan", "Islamabad"),
        ("Bangladesh", "Dhaka"),
        ("Nepal", "Kathmandu"),
        ("Sri Lanka", "Sri Jayawardenepura Kotte (and Colombo is the commercial capital)"),
    ]
    for country, capital in country_capitals:
        pairs.append({
            "prompt": f"What is the capital of {country}?",
            "response": f"The capital of {country} is {capital}.",
        })
        clean_cap = capital.split(" (")[0]
        pairs.append({
            "prompt": f"{clean_cap} is the capital of which country?",
            "response": f"{clean_cap} is the capital of {country}.",
        })

    # Additional reverse capital questions for major countries already in corpus
    reverse_only = [
        ("Ottawa", "Canada"),
        ("Canberra", "Australia"),
        ("Seoul", "South Korea"),
        ("Beijing", "China"),
        ("Berlin", "Germany"),
        ("Rome", "Italy"),
        ("London", "the United Kingdom"),
        ("Washington, D.C.", "the United States"),
        ("Brasilia", "Brazil"),
        ("Moscow", "Russia"),
    ]
    for cap, country in reverse_only:
        pairs.append({
            "prompt": f"{cap} is the capital of which country?",
            "response": f"{cap} is the capital of {country}.",
        })

    pairs.extend([
        {"prompt": "Which ocean is between North America and Europe?", "response": "The Atlantic Ocean lies between North America and Europe."},
        {"prompt": "Which ocean is south of India?", "response": "The Indian Ocean lies south of India."},
        {"prompt": "Which is the smallest and shallowest of the world's major oceans?", "response": "The Arctic Ocean is the smallest and shallowest of the world's major oceans."},
        {"prompt": "Which continent is the smallest by land area?", "response": "Australia (Oceania) is the smallest continent by land area."},
        {"prompt": "Which continent has no permanent human population?", "response": "Antarctica has no permanent residents, only rotating teams of scientists and researchers."},
        {"prompt": "What is the largest hot desert in the world?", "response": "The Sahara Desert in northern Africa is the largest hot desert in the world."},
        {"prompt": "Which mountain range separates India from Tibet?", "response": "The Himalayas separate India from the Tibetan Plateau."},
        {"prompt": "Which river flows through Egypt?", "response": "The Nile River flows northward through Egypt into the Mediterranean Sea."},
        {"prompt": "Which river carries the largest volume of water in the world?", "response": "The Amazon River in South America carries the largest volume of water of any river."},
        {"prompt": "What is the tallest mountain in Africa?", "response": "Mount Kilimanjaro in Tanzania is the tallest mountain in Africa at about 5,895 meters."},
        {"prompt": "Which line divides Earth into the Northern and Southern Hemispheres?", "response": "The Equator divides Earth into the Northern and Southern Hemispheres."},
        {"prompt": "Which line marks 0 degrees longitude?", "response": "The Prime Meridian, passing through Greenwich, London, marks 0 degrees longitude."},
    ])

    # 2. Math, Percentages, Units & Quantitative Logic
    pct_cases = [
        (5, 200, 10),
        (10, 100, 10),
        (10, 300, 30),
        (10, 500, 50),
        (15, 200, 30),
        (15, 60, 9),
        (20, 150, 30),
        (20, 250, 50),
        (25, 80, 20),
        (25, 200, 50),
        (30, 90, 27),
        (40, 50, 20),
        (50, 60, 30),
        (50, 120, 60),
        (50, 200, 100),
        (75, 80, 60),
    ]
    for i, (p, n, ans) in enumerate(pct_cases):
        if i % 2 == 0:
            pairs.append({
                "prompt": f"What is {p}% of {n}?",
                "response": f"{p}% of {n} is {ans} (because {p}/100 * {n} = {ans}).",
            })
        else:
            pairs.append({
                "prompt": f"Calculate {p} percent of {n}.",
                "response": f"{p} percent of {n} equals {ans}.",
            })

    pairs.extend([
        {"prompt": "How do you calculate a percentage of a number?", "response": "Multiply the number by the percentage and divide by 100. For example, 20% of 150 is (20 * 150) / 100 = 30."},
        {"prompt": "What is the square root of 9?", "response": "The square root of 9 is 3."},
        {"prompt": "What is the square root of 16?", "response": "The square root of 16 is 4."},
        {"prompt": "What is the square root of 25?", "response": "The square root of 25 is 5."},
        {"prompt": "What is the square root of 36?", "response": "The square root of 36 is 6."},
        {"prompt": "What is the square root of 49?", "response": "The square root of 49 is 7."},
        {"prompt": "What is the square root of 81?", "response": "The square root of 81 is 9."},
        {"prompt": "What is the square root of 100?", "response": "The square root of 100 is 10."},
        {"prompt": "What is the square root of 121?", "response": "The square root of 121 is 11."},
        {"prompt": "What is the square root of 169?", "response": "The square root of 169 is 13."},
        {"prompt": "What is the square root of 196?", "response": "The square root of 196 is 14."},
        {"prompt": "What is the square root of 225?", "response": "The square root of 225 is 15."},
        {"prompt": "What is 6 multiplied by 7?", "response": "6 multiplied by 7 equals 42."},
        {"prompt": "What is 8 multiplied by 9?", "response": "8 multiplied by 9 equals 72."},
        {"prompt": "What is 9 multiplied by 9?", "response": "9 multiplied by 9 equals 81."},
        {"prompt": "What is 11 multiplied by 11?", "response": "11 multiplied by 11 equals 121."},
        {"prompt": "What is 13 multiplied by 13?", "response": "13 multiplied by 13 equals 169."},
        {"prompt": "What is 15 multiplied by 4?", "response": "15 multiplied by 4 equals 60."},
        {"prompt": "What is the sum of interior angles of a square?", "response": "The four interior angles of a square add up to 360 degrees (four 90-degree angles)."},
        {"prompt": "What is the sum of interior angles of a pentagon?", "response": "The interior angles of a pentagon add up to 540 degrees."},
        {"prompt": "What is the sum of interior angles of a hexagon?", "response": "The interior angles of a hexagon add up to 720 degrees."},
        {"prompt": "How many degrees is a right angle?", "response": "A right angle measures exactly 90 degrees."},
        {"prompt": "How many degrees are on a straight line?", "response": "A straight line forms an angle of 180 degrees."},
        {"prompt": "How do you find the area of a rectangle?", "response": "Multiply its length by its width (Area = length * width)."},
        {"prompt": "How do you find the area of a triangle?", "response": "Multiply half the base by the height (Area = 0.5 * base * height)."},
        {"prompt": "How many millimeters are in a centimeter?", "response": "There are 10 millimeters in 1 centimeter."},
        {"prompt": "How many milliliters are in a liter?", "response": "There are 1,000 milliliters in 1 liter."},
        {"prompt": "How many meters are in 2 kilometers?", "response": "There are 2,000 meters in 2 kilometers, since 1 kilometer equals 1,000 meters."},
        {"prompt": "How many grams are in 3 kilograms?", "response": "There are 3,000 grams in 3 kilograms, since 1 kilogram equals 1,000 grams."},
        {"prompt": "How many minutes are in 2 hours?", "response": "There are 120 minutes in 2 hours."},
        {"prompt": "How many hours are in 2 days?", "response": "There are 48 hours in 2 days (2 * 24 = 48)."},
        {"prompt": "How many months are in a year?", "response": "There are 12 months in a year."},
        {"prompt": "How many days are in a week?", "response": "There are 7 days in a week."},
        {"prompt": "How many inches are in a foot?", "response": "There are 12 inches in 1 foot."},
        {"prompt": "How many ounces are in a pound?", "response": "There are 16 ounces in 1 pound."},
        {"prompt": "Which is heavier: 1 kg of cotton or 1 kg of bricks?", "response": "Neither is heavier — they weigh the exact same because both have a mass of 1 kilogram."},
        {"prompt": "Which weighs more: 2 kg of wood or 2 kg of steel?", "response": "They weigh the exact same: both are 2 kilograms, even though steel is denser and takes up less space."},
        {"prompt": "Why does 500 grams of sand weigh the same as 500 grams of wool?", "response": "Because weight depends on total mass, and both amounts have the exact same mass of 500 grams."},
    ])

    # 3. Science, Astronomy, Physics, Chemistry & Biology
    pairs.extend([
        {"prompt": "Which planet is the hottest in our solar system?", "response": "Venus is the hottest planet in our solar system because its thick carbon dioxide atmosphere traps heat in a runaway greenhouse effect."},
        {"prompt": "Which planet is famous for its prominent ring system?", "response": "Saturn is famous for its bright, wide ring system made of ice and rock particles."},
        {"prompt": "Which planet rotates on its side?", "response": "Uranus rotates on its side with an axial tilt of nearly 98 degrees."},
        {"prompt": "Which is the farthest major planet from the Sun?", "response": "Neptune is the farthest major planet from the Sun in our solar system."},
        {"prompt": "What kind of celestial body is the Sun?", "response": "The Sun is a G-type main-sequence star (yellow dwarf) powered by nuclear fusion of hydrogen into helium."},
        {"prompt": "What is a light-year?", "response": "A light-year is the distance light travels in a vacuum in one Julian year, roughly 9.46 trillion kilometers."},
        {"prompt": "How fast does sound travel in dry air at room temperature?", "response": "Sound travels at about 343 meters per second in dry air at 20 degrees Celsius."},
        {"prompt": "Why is Mars covered in reddish dust?", "response": "Mars looks red because iron-rich minerals on its surface have oxidized, forming iron oxide (rust)."},
        {"prompt": "What causes ocean tides on Earth?", "response": "Ocean tides are mainly caused by the gravitational pull of the Moon (and to a smaller extent, the Sun) on Earth's oceans."},
        {"prompt": "What happens during a solar eclipse?", "response": "A solar eclipse occurs when the Moon passes directly between the Sun and Earth, casting a shadow on Earth."},
        {"prompt": "What happens during a lunar eclipse?", "response": "A lunar eclipse occurs when Earth passes directly between the Sun and the Moon, casting Earth's shadow onto the Moon."},
        {"prompt": "What is the chemical formula for carbon dioxide?", "response": "The chemical formula for carbon dioxide is CO2 (one carbon atom and two oxygen atoms)."},
        {"prompt": "What is the chemical formula for table salt?", "response": "Table salt is sodium chloride, with the chemical formula NaCl."},
        {"prompt": "What is the chemical formula for methane?", "response": "The chemical formula for methane is CH4."},
        {"prompt": "What is the chemical symbol for iron?", "response": "The chemical symbol for iron is Fe."},
        {"prompt": "What is the chemical symbol for silver?", "response": "The chemical symbol for silver is Ag."},
        {"prompt": "What is the chemical symbol for sodium?", "response": "The chemical symbol for sodium is Na."},
        {"prompt": "What is the chemical symbol for nitrogen?", "response": "The chemical symbol for nitrogen is N."},
        {"prompt": "What is the pH of pure neutral water?", "response": "Pure water has a neutral pH of 7 at 25 degrees Celsius; values below 7 are acidic and values above 7 are basic."},
        {"prompt": "Which gas makes up most of Earth's atmosphere?", "response": "Nitrogen makes up about 78% of Earth's atmosphere, while oxygen makes up about 21%."},
        {"prompt": "What is evaporation?", "response": "Evaporation is the process in which a liquid changes into a gas at its surface below the boiling point."},
        {"prompt": "What is condensation?", "response": "Condensation is the process in which a gas cools and turns back into a liquid, such as water droplets forming on a cold glass."},
        {"prompt": "What is the difference between kinetic and potential energy?", "response": "Kinetic energy is the energy of motion, while potential energy is stored energy due to position or state."},
        {"prompt": "What does Newton's first law of motion state?", "response": "An object at rest stays at rest and an object in motion keeps moving at constant velocity unless acted on by a net external force."},
        {"prompt": "What does Newton's second law of motion state?", "response": "Force equals mass times acceleration (F = m * a)."},
        {"prompt": "Which organ in the human body brings oxygen into the blood?", "response": "The lungs bring oxygen into the bloodstream and remove carbon dioxide when you breathe."},
        {"prompt": "Which organ controls thoughts, memory, and movement?", "response": "The brain is the control center of the nervous system, managing thoughts, memory, senses, and movement."},
        {"prompt": "What do red blood cells do?", "response": "Red blood cells carry oxygen from the lungs to tissues throughout the body using hemoglobin."},
        {"prompt": "What do white blood cells do?", "response": "White blood cells are part of the immune system and help defend the body against infections and disease."},
        {"prompt": "What is chlorophyll?", "response": "Chlorophyll is the green pigment in plants that absorbs sunlight to drive photosynthesis."},
        {"prompt": "What is cellular respiration?", "response": "Cellular respiration is the process cells use to break down glucose with oxygen to release usable energy (ATP), water, and carbon dioxide."},
        {"prompt": "What are mitochondria?", "response": "Mitochondria are organelles in cells that generate most of the cell's chemical energy (ATP), earning the nickname powerhouses of the cell."},
        {"prompt": "What is the difference between RNA and DNA?", "response": "DNA is usually double-stranded and stores long-term genetic instructions, while RNA is usually single-stranded and helps turn those instructions into proteins."},
        {"prompt": "What is an ecosystem?", "response": "An ecosystem is a community of living organisms interacting with each other and with their non-living physical environment."},
    ])

    # 4. History, Literature & Arts
    pairs.extend([
        {"prompt": "Who achieved the first powered airplane flight in 1903?", "response": "Orville and Wilbur Wright (the Wright brothers) achieved the first powered, controlled airplane flight in 1903."},
        {"prompt": "Who pioneered research on radioactivity and won two Nobel Prizes?", "response": "Marie Curie pioneered research on radioactivity and became the first person to win two Nobel Prizes, in Physics and Chemistry."},
        {"prompt": "Who invented the movable-type printing press in Europe?", "response": "Johannes Gutenberg invented the movable-type printing press in Europe around 1440."},
        {"prompt": "Who invented the World Wide Web?", "response": "Tim Berners-Lee invented the World Wide Web in 1989 while working at CERN."},
        {"prompt": "Who is often considered the first computer programmer?", "response": "Ada Lovelace is widely recognized as the first computer programmer for her 1843 notes on Charles Babbage's Analytical Engine."},
        {"prompt": "Who helped pioneer modern computer science and codebreaking in World War II?", "response": "Alan Turing made foundational contributions to computer science, algorithms, and breaking the Enigma cipher during World War II."},
        {"prompt": "Who painted The Starry Night?", "response": "Dutch Post-Impressionist painter Vincent van Gogh painted The Starry Night in 1889."},
        {"prompt": "Who sculpted the marble statue David and painted the Sistine Chapel ceiling?", "response": "Michelangelo sculpted David and painted the ceiling of the Sistine Chapel."},
        {"prompt": "Who wrote Pride and Prejudice?", "response": "Jane Austen wrote Pride and Prejudice, published in 1813."},
        {"prompt": "Who wrote 1984 and Animal Farm?", "response": "George Orwell wrote the novels 1984 and Animal Farm."},
        {"prompt": "Who wrote A Christmas Carol and Oliver Twist?", "response": "Charles Dickens wrote A Christmas Carol and Oliver Twist."},
        {"prompt": "Who wrote the Iliad and the Odyssey?", "response": "The ancient Greek epic poems the Iliad and the Odyssey are attributed to Homer."},
        {"prompt": "When did World War I begin and end?", "response": "World War I lasted from 1914 to 1918."},
        {"prompt": "When was the United Nations founded?", "response": "The United Nations was founded in 1945 after World War II."},
        {"prompt": "What was the Renaissance?", "response": "The Renaissance was a cultural, artistic, and scientific rebirth in Europe from the 14th to the 17th century."},
        {"prompt": "What was the Industrial Revolution?", "response": "The Industrial Revolution was the transition from hand production to machine-powered manufacturing starting in the late 18th century."},
        {"prompt": "What is the Magna Carta?", "response": "The Magna Carta, signed in 1215 in England, established that even the king is subject to the law."},
    ])

    # 5. Technology, AI & Programming
    pairs.extend([
        {"prompt": "What is a Python list?", "response": "A Python list is an ordered, mutable collection of items written with square brackets, such as [1, 2, 3]."},
        {"prompt": "What is a Python dictionary?", "response": "A Python dictionary stores key-value pairs for fast lookup, written with curly braces like {'name': 'KAIN'}."},
        {"prompt": "What is a Python tuple?", "response": "A Python tuple is an ordered, immutable sequence written with parentheses, such as (10, 20)."},
        {"prompt": "How do you handle errors in Python?", "response": "Use a try and except block in Python to catch and handle exceptions without crashing the program."},
        {"prompt": "What does pip do in Python?", "response": "pip is Python's package installer used to install and manage third-party libraries."},
        {"prompt": "What is a virtual environment in Python?", "response": "A virtual environment is an isolated Python directory that keeps a project's packages separate from system packages."},
        {"prompt": "What does git commit do?", "response": "git commit records a snapshot of staged file changes into the repository's history with a message."},
        {"prompt": "What does git status show?", "response": "git status shows the current branch along with modified, staged, and untracked files in your working tree."},
        {"prompt": "What is a branch in Git?", "response": "A Git branch is an independent line of development that lets you work on features without altering the main branch until merged."},
        {"prompt": "What is JSON?", "response": "JSON (JavaScript Object Notation) is a lightweight, human-readable text format for storing and exchanging structured data."},
        {"prompt": "What is an API?", "response": "An API (Application Programming Interface) is a defined set of rules and endpoints that lets two software programs communicate."},
        {"prompt": "What is HTTPS?", "response": "HTTPS is HTTP encrypted with TLS/SSL so data sent between a browser and a server stays private and tamper-resistant."},
        {"prompt": "What does DNS stand for?", "response": "DNS stands for Domain Name System, which translates human-friendly domain names into numeric IP addresses."},
        {"prompt": "What is an operating system?", "response": "An operating system (such as Windows, Linux, or macOS) manages computer hardware, memory, files, and running programs."},
        {"prompt": "What is the difference between RAM and an SSD?", "response": "RAM is very fast temporary working memory cleared on power-off, while an SSD provides slower persistent storage that keeps files saved."},
        {"prompt": "What is a compiler?", "response": "A compiler translates human-written source code into machine code or lower-level instructions before the program runs."},
        {"prompt": "What is recursion in programming?", "response": "Recursion is a technique where a function calls itself on a smaller subproblem until it reaches a base case."},
        {"prompt": "What is overfitting in machine learning?", "response": "Overfitting happens when a model memorizes training examples too closely and performs poorly on new, unseen questions or data."},
        {"prompt": "What is a transformer neural network?", "response": "A transformer is a neural network architecture that uses self-attention to weigh relationships across tokens in a sequence."},
        {"prompt": "What is tokenization in language models?", "response": "Tokenization splits text into smaller pieces called tokens (characters, subwords, or words) and maps each token to a numeric ID."},
    ])

    # 6. Conversational, Identity, Honesty, Economics & Anti-Bleed
    pairs.extend([
        {"prompt": "Introduce yourself briefly.", "response": "Hi! I am KAIN, a 100M+-parameter autonomous neural network created by Kavinitin M under KAIN CORP."},
        {"prompt": "Who founded KAIN CORP?", "response": "Kavinitin M founded KAIN CORP and built KAIN."},
        {"prompt": "Can you feel tired or hungry?", "response": "No, I am a software AI running on a computer, so I never feel tired, hungry, or sleepy."},
        {"prompt": "What happens if you do not know an answer?", "response": "If I am not sure about something, I will tell you honestly instead of making up facts."},
        {"prompt": "Thank you very much, KAIN!", "response": "You are very welcome! Happy to help anytime."},
        {"prompt": "Thanks a lot for your help!", "response": "You are welcome! Let me know whenever you need more help."},
        {"prompt": "See you later!", "response": "See you later! Take care and reach out anytime."},
        {"prompt": "Bye for now!", "response": "Goodbye for now! Take care and have a great day."},
        {"prompt": "Good morning KAIN, how are you?", "response": "Good morning! I am doing great and ready to help you today."},
        {"prompt": "How is your day going?", "response": "Things are going well on my end! How can I help you today?"},
        {"prompt": "Tell me a short science joke.", "response": "Why can't you trust atoms? Because they make up everything!"},
        {"prompt": "Tell me a short math joke.", "response": "Why was six afraid of seven? Because seven, eight, nine!"},
        {"prompt": "What is compound interest?", "response": "Compound interest is interest earned on both the original money and the interest already added, making savings grow faster over time."},
        {"prompt": "What is supply and demand?", "response": "Supply is how much of a good is available, and demand is how much people want it; together they help set market prices."},
        {"prompt": "How can someone remember what they study?", "response": "Use active recall by testing yourself without notes, space study sessions over several days, and explain concepts in simple words."},
        {"prompt": "Explain photosynthesis in one simple sentence.", "response": "Photosynthesis is how green plants use sunlight, water, and carbon dioxide to make sugar for food and release oxygen."},
        {"prompt": "Why does ice float on water?", "response": "Ice floats on liquid water because water expands when it freezes, making ice less dense than liquid water."},
        {"prompt": "Why do seasons reverse between the Northern and Southern Hemispheres?", "response": "Because Earth's axis stays tilted in the same direction, when one hemisphere tilts toward the Sun in summer, the other tilts away in winter."},
    ])

    return pairs


EXPANDED_QA_PAIRS = _build_expanded_qa_pairs()


def parse_qa_finetune(path: Path) -> list[dict]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\n\s*\n", text)
    pairs = []
    for b in blocks:
        q_m = re.search(r"Question:\s*(.+)", b)
        a_m = re.search(r"Answer:\s*(.+)", b, re.DOTALL)
        if q_m and a_m:
            q = q_m.group(1).strip()
            a = a_m.group(1).strip()
            if q and a and len(a) < 500:
                pairs.append({"prompt": q, "response": a})
    return pairs


def filter_zero_leakage(items: list[dict], unseen_sigs: list[dict]) -> tuple[list[dict], list[tuple[str, str]]]:
    """Deduplicate items and remove any exact, normalized, or near-duplicate overlap with unseen tests."""
    seen_raw: set[str] = set()
    seen_norm: set[str] = set()
    kept: list[dict] = []
    rejected: list[tuple[str, str]] = []

    for item in items:
        p = item["prompt"].strip()
        r = item["response"].strip()
        if not p or not r:
            continue
        reason = check_leakage(p, unseen_sigs)
        if reason is not None:
            rejected.append((p, reason))
            continue
        raw_key = p.lower()
        norm_key = canonicalize_prompt(p)
        if raw_key in seen_raw or (norm_key and norm_key in seen_norm):
            continue
        seen_raw.add(raw_key)
        if norm_key:
            seen_norm.add(norm_key)
        kept.append({"prompt": p, "response": r})

    return kept, rejected


def verify_zero_leakage(corpus: list[dict], unseen_sigs: list[dict]) -> None:
    """Assert 0 exact, 0 normalized, and 0 near-duplicate overlaps against unseen tests."""
    leaks = []
    for item in corpus:
        reason = check_leakage(item["prompt"], unseen_sigs)
        if reason is not None:
            leaks.append((item["prompt"], reason))
    if leaks:
        preview = "\n".join(f"  - {p!r}: {why}" for p, why in leaks[:10])
        raise AssertionError(f"Zero-leakage verification failed with {len(leaks)} leaks:\n{preview}")


def main():
    unseen_sigs = load_unseen_signatures(UNSEEN_TEST)
    conv = json.loads(CONV_CORPUS.read_text(encoding="utf-8"))
    qa_ft = parse_qa_finetune(QA_FINETUNE)

    combined = UNIVERSAL_QA_PAIRS + EXPANDED_QA_PAIRS + conv + qa_ft
    merged, rejected = filter_zero_leakage(combined, unseen_sigs)
    verify_zero_leakage(merged, unseen_sigs)

    OUT_CORPUS.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    # NOTE: UNSEEN_TEST (data/unseen_random_50_test.json) is strictly read-only and NEVER overwritten.

    print(f"Base Universal QA pairs : {len(UNIVERSAL_QA_PAIRS)}")
    print(f"Expanded QA pairs       : {len(EXPANDED_QA_PAIRS)}")
    print(f"Conv corpus pairs       : {len(conv)}")
    print(f"QA finetune pairs       : {len(qa_ft)}")
    print(f"Filtered out (leakage)  : {len(rejected)}")
    for p, why in rejected:
        print(f"  [STRIPPED] {p!r} -> {why}")
    print(f"Total sanitized corpus  : {len(merged)} pairs -> {OUT_CORPUS}")
    print(f"Zero-leakage check PASS : 0 exact / 0 normalized / 0 near-duplicate vs {len(unseen_sigs)} unseen tests")


if __name__ == "__main__":
    main()
