"""
Build Unified Multi-Domain SFT Curriculum for KAIN 100M
=======================================================
Merges:
1. data/kain_instruct_corpus.json (84 core Claude-style pairs)
2. data/ai_teacher_corpus.json (Nemotron-generated science pairs)
3. Structured encyclopedic Q&A lessons across Geography, Elements, Physics,
   Biology, Computer Science, History, Philosophy, and Math/Conversions.
Saves to data/kain_unified_corpus.json for single-pass shuffled SFT
(eliminating sequential catastrophic forgetting).
"""

import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(r"d:\KAIN CORP\KAIN_AI")
OUT_FILE = ROOT / "data" / "kain_unified_corpus.json"


def build_encyclopedic_lessons() -> List[Dict[str, str]]:
    lessons: List[Dict[str, str]] = []

    # 1. World Geography & Capitals
    capitals = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Germany", "Berlin"),
        ("Italy", "Rome"), ("United States", "Washington, D.C."), ("United Kingdom", "London"),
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
        ("Sri Lanka", "Sri Jayawardenepura Kotte"), ("Nepal", "Kathmandu"), ("Iran", "Tehran"),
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
    for country, cap in capitals:
        lessons.append({
            "prompt": f"What is the capital of {country}?",
            "response": f"The capital of {country} is {cap}."
        })
    for country, cap in capitals[:50]:
        lessons.append({
            "prompt": f"{cap} is the capital city of which country?",
            "response": f"{cap} is the capital city of {country}."
        })

    geo_facts = [
        ("What is the longest river in Africa?", "The Nile River is the longest river in Africa, flowing northward for roughly 6,650 kilometers."),
        ("What is the largest river by discharge?", "The Amazon River in South America is the largest river in the world by water discharge."),
        ("What is the largest continent by area?", "Asia is the largest continent on Earth by both land area and population."),
        ("What is the smallest continent by area?", "Australia is the smallest continent on Earth by land area."),
        ("What is the largest hot desert in the world?", "The Sahara Desert in North Africa is the largest hot desert in the world."),
        ("Which ocean lies between Europe and North America?", "The Atlantic Ocean lies between Europe and North America."),
        ("Which ocean lies south of India?", "The Indian Ocean lies directly south of India."),
        ("What is the deepest point in Earth's oceans?", "Challenger Deep in the Mariana Trench is the deepest known point in Earth's oceans."),
        ("Which mountain range separates Europe and Asia?", "The Ural Mountains form the traditional physiographic boundary separating Europe and Asia."),
        ("Which mountain range contains Mount Everest?", "The Himalayas contain Mount Everest, the highest peak above sea level."),
        ("Which river flows through London?", "The River Thames flows through London, England."),
        ("Which river flows through Paris?", "The Seine River flows through the heart of Paris, France."),
        ("Which river flows through Cairo?", "The Nile River flows northward through Cairo, Egypt."),
        ("What is the largest island in the world?", "Greenland is the world's largest island that is not a continent."),
        ("Which country has the largest land area?", "Russia is the largest country in the world by total land area."),
        ("Which continent has no permanent human population?", "Antarctica has no permanent indigenous human population, hosting only rotating scientific researchers."),
        ("What imaginary line divides the Northern and Southern Hemispheres?", "The Equator is the imaginary line of 0 degrees latitude dividing the Northern and Southern Hemispheres."),
        ("What is the zero-degree line of longitude called?", "The Prime Meridian, passing through Greenwich, London, is the zero-degree line of longitude."),
        ("Which sea is the saltiest major body of water near Jordan?", "The Dead Sea, bordered by Jordan and Israel, is one of the saltiest bodies of water on Earth."),
        ("Which strait separates Spain from Morocco?", "The Strait of Gibraltar separates Spain in Europe from Morocco in Africa."),
        ("Which canal connects the Atlantic and Pacific Oceans?", "The Panama Canal connects the Atlantic and Pacific Oceans across the Isthmus of Panama."),
        ("Which canal connects the Mediterranean Sea and the Red Sea?", "The Suez Canal in Egypt connects the Mediterranean Sea to the Red Sea."),
        ("What is the largest country in South America?", "Brazil is the largest country in South America by both area and population."),
        ("What is the largest country in Africa by area?", "Algeria is the largest country in Africa by total land area."),
        ("Which US state is the largest by area?", "Alaska is the largest U.S. state by land area."),
        ("Which US state is an archipelago in the Pacific?", "Hawaii is a U.S. state formed by a volcanic archipelago in the central Pacific Ocean."),
    ]
    for p, r in geo_facts:
        lessons.append({"prompt": p, "response": r})

    # 2. Chemical Elements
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
    for num, name, sym in elements:
        lessons.append({
            "prompt": f"What is the atomic number of {name}?",
            "response": f"The atomic number of {name} is {num}, meaning each atom has {num} protons."
        })
        lessons.append({
            "prompt": f"What is the chemical symbol for {name}?",
            "response": f"The chemical symbol for {name} on the periodic table is {sym}."
        })

    # 3. Physics, Chemistry, Biology
    science_facts = [
        ("What is the SI unit of force?", "The SI unit of force is the newton (N)."),
        ("What is the SI unit of energy?", "The SI unit of energy is the joule (J)."),
        ("What is the SI unit of power?", "The SI unit of power is the watt (W), equal to one joule per second."),
        ("What is the SI unit of electric current?", "The SI unit of electric current is the ampere (A)."),
        ("What is the SI unit of voltage?", "The SI unit of electric potential or voltage is the volt (V)."),
        ("What is the SI unit of electrical resistance?", "The SI unit of electrical resistance is the ohm."),
        ("What is the SI unit of frequency?", "The SI unit of frequency is the hertz (Hz)."),
        ("What is the SI unit of pressure?", "The SI unit of pressure is the pascal (Pa)."),
        ("What is the SI unit of electric charge?", "The SI unit of electric charge is the coulomb (C)."),
        ("What is Ohm's law?", "Ohm's law states that voltage equals current multiplied by resistance: V = I * R."),
        ("What is kinetic energy?", "Kinetic energy is the energy of motion, given by KE = 1/2 * m * v^2."),
        ("What is potential energy?", "Potential energy is stored energy based on position or configuration, such as gravitational potential energy mgh."),
        ("What is momentum?", "Momentum is the product of an object's mass and velocity: p = m * v."),
        ("What is acceleration due to gravity on Earth?", "Standard acceleration due to gravity near Earth's surface is approximately 9.8 meters per second squared."),
        ("What is refraction of light?", "Refraction is the bending of light as it passes from one medium into another of different refractive index and speed."),
        ("What is reflection of light?", "Reflection occurs when light bounces off a surface such that the angle of incidence equals the angle of reflection."),
        ("What is sound unable to travel through?", "Sound cannot travel through a vacuum because mechanical waves require a material medium."),
        ("What particle has a negative electric charge?", "The electron is the subatomic particle carrying a negative electric charge."),
        ("What particle has a positive electric charge?", "The proton is the subatomic particle in an atomic nucleus carrying a positive electric charge."),
        ("What particle in an atom has no electric charge?", "The neutron is the subatomic particle in an atomic nucleus with zero net electric charge."),
        ("What is nuclear fusion?", "Nuclear fusion is the process of combining light atomic nuclei, such as hydrogen into helium, releasing enormous energy."),
        ("What is nuclear fission?", "Nuclear fission is the splitting of a heavy atomic nucleus into lighter nuclei, releasing energy."),
        ("What is absolute zero in Celsius?", "Absolute zero is -273.15 degrees Celsius, the lowest possible thermodynamic temperature."),
        ("What is the boiling point of water at sea level in Celsius?", "Pure water boils at 100 degrees Celsius at standard sea-level atmospheric pressure."),
        ("What is the freezing point of water in Celsius?", "Pure water freezes at 0 degrees Celsius under standard atmospheric pressure."),
        ("What is Hooke's law about?", "Hooke's law describes the force needed to extend or compress a spring as proportional to its extension: F = kx."),
        ("What is Archimedes' principle?", "Archimedes' principle states that the upward buoyant force on a submerged body equals the weight of the fluid it displaces."),
        ("What is the Doppler effect?", "The Doppler effect is the observed change in wave frequency when the source and observer move relative to each other."),
        ("What is a photon?", "A photon is the elementary quantum particle of light and electromagnetic radiation."),
        ("What is dark matter?", "Dark matter is an invisible form of matter inferred from gravitational effects on galaxies and cosmic structure."),
        ("What is a black hole?", "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape beyond its event horizon."),
        ("What is the Milky Way?", "The Milky Way is the barred spiral galaxy that contains our Solar System."),
        ("What is the closest star to Earth?", "The Sun is the closest star to Earth."),
        ("What planet is closest to the Sun?", "Mercury is the closest planet to the Sun in our Solar System."),
        ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our Solar System."),
        ("Which planet is known as the Red Planet?", "Mars is known as the Red Planet due to iron oxide on its surface."),
        ("Which planet has prominent icy rings?", "Saturn is famous for its prominent system of icy rings."),
        ("How long does Earth take to orbit the Sun?", "Earth takes approximately 365.25 days, or one year, to complete one orbit around the Sun."),
        ("What causes tides on Earth?", "Ocean tides on Earth are primarily caused by the gravitational pull of the Moon and the Sun."),
        ("What is RNA?", "RNA (ribonucleic acid) is a single-stranded nucleic acid essential for coding, decoding, and expressing genes into proteins."),
        ("What is the chemical formula for carbon dioxide?", "The chemical formula for carbon dioxide is CO2."),
        ("What is the chemical formula for table salt?", "The chemical formula for table salt (sodium chloride) is NaCl."),
        ("What is the chemical formula for methane?", "The chemical formula for methane is CH4."),
        ("What is the chemical formula for ammonia?", "The chemical formula for ammonia is NH3."),
        ("What is the pH of pure neutral water?", "Pure neutral water has a pH of 7 at 25 degrees Celsius."),
        ("What is an acid?", "An acid is a substance that donates hydrogen ions (H+ protons) in solution and has a pH below 7."),
        ("What is a base in chemistry?", "A base is a substance that accepts protons or produces hydroxide ions (OH-) in solution, with a pH above 7."),
        ("What is a covalent bond?", "A covalent bond is a chemical bond formed by the sharing of electron pairs between atoms."),
        ("What is an ionic bond?", "An ionic bond is formed by the electrostatic attraction between oppositely charged ions after electron transfer."),
        ("What gas do humans inhale to survive?", "Humans inhale oxygen (O2) to support cellular respiration."),
        ("What gas makes up most of Earth's atmosphere?", "Nitrogen makes up about 78% of Earth's dry atmosphere."),
        ("What is osmosis?", "Osmosis is the net movement of water molecules across a selectively permeable membrane toward higher solute concentration."),
        ("What is mitosis?", "Mitosis is the process of cell division that produces two genetically identical daughter cells."),
        ("What is meiosis?", "Meiosis is a specialized cell division producing gametes with half the original chromosome count."),
        ("How many chromosomes do humans normally have?", "Normal human somatic cells contain 46 chromosomes arranged in 23 pairs."),
        ("What organ pumps blood through the human body?", "The heart is the muscular organ that pumps blood throughout the circulatory system."),
        ("What cells carry oxygen in human blood?", "Red blood cells (erythrocytes) carry oxygen using the protein hemoglobin."),
        ("What is the largest organ of the human body?", "The skin is the largest organ of the human body."),
        ("What part of the cell contains genetic material in eukaryotes?", "The nucleus houses the cell's genetic material in eukaryotic organisms."),
        ("What organelle synthesizes proteins?", "The ribosome is the molecular machine that synthesizes proteins from amino acids."),
        ("What is cellular respiration?", "Cellular respiration is the metabolic process that converts glucose and oxygen into ATP energy."),
        ("What is a catalyst?", "A catalyst speeds up a chemical reaction by lowering activation energy without being consumed."),
        ("What metal is liquid at room temperature?", "Mercury is the only metallic element that is liquid at standard room temperature."),
        ("What is the hardest naturally occurring mineral?", "Diamond is the hardest naturally occurring mineral on the Mohs scale."),
        ("What is insulin?", "Insulin is a hormone produced by the pancreas that regulates blood sugar (glucose) levels."),
        ("What is homeostasis?", "Homeostasis is the ability of an organism to maintain a stable internal physiological balance."),
        ("What is a vaccine?", "A vaccine stimulates the immune system to produce antibodies and memory against a specific disease."),
        ("What is an antibiotic used to treat?", "Antibiotics are medications used specifically to treat bacterial infections."),
    ]
    for p, r in science_facts:
        lessons.append({"prompt": p, "response": r})

    # 4. Python & Computer Science
    cs_facts = [
        ("What is inheritance in OOP?", "Inheritance allows a child subclass to acquire attributes and methods from a parent class."),
        ("What is polymorphism in OOP?", "Polymorphism allows objects of different types to be accessed through the same interface."),
        ("What is encapsulation in OOP?", "Encapsulation bundles data and methods inside a class while restricting direct access to private state."),
        ("What is the time complexity of binary search?", "Binary search runs in O(log n) logarithmic time on sorted arrays."),
        ("What is the average time complexity of hash table lookup?", "Hash table lookup has an average time complexity of O(1) constant time."),
        ("What is the average time complexity of quicksort?", "Quicksort has an average-case time complexity of O(n log n)."),
        ("What is the worst-case time complexity of bubble sort?", "Bubble sort has a worst-case time complexity of O(n^2)."),
        ("What is a stack data structure?", "A stack is a LIFO (Last In, First Out) linear data structure."),
        ("What is a queue data structure?", "A queue is a FIFO (First In, First Out) linear data structure."),
        ("What is a linked list?", "A linked list is a linear data structure of nodes where each node holds data and a pointer to the next node."),
        ("What is a binary tree?", "A binary tree is a hierarchical tree data structure in which each node has at most two children: left and right."),
        ("What is Breadth-First Search (BFS)?", "Breadth-First Search explores a graph level by level using a queue."),
        ("What is Depth-First Search (DFS)?", "Depth-First Search explores as deep as possible along each branch using a stack or recursion."),
        ("What does HTTP status code 200 mean?", "HTTP status code 200 means OK, indicating the request succeeded."),
        ("What does HTTP status code 404 mean?", "HTTP status code 404 means Not Found, indicating the requested resource does not exist on the server."),
        ("What does HTTP status code 500 mean?", "HTTP status code 500 means Internal Server Error, indicating an unexpected server failure."),
        ("What does HTTP status code 401 mean?", "HTTP status code 401 means Unauthorized, indicating missing or invalid authentication."),
        ("What does HTTP status code 403 mean?", "HTTP status code 403 means Forbidden, indicating the server refuses access."),
        ("What does SQL stand for?", "SQL stands for Structured Query Language."),
        ("What does HTML stand for?", "HTML stands for HyperText Markup Language."),
        ("What does CSS stand for?", "CSS stands for Cascading Style Sheets."),
        ("What does JSON stand for?", "JSON stands for JavaScript Object Notation."),
        ("What does API stand for?", "API stands for Application Programming Interface."),
        ("What does CPU stand for?", "CPU stands for Central Processing Unit."),
        ("What does GPU stand for?", "GPU stands for Graphics Processing Unit."),
        ("What does RAM stand for?", "RAM stands for Random Access Memory."),
        ("What does DNS stand for?", "DNS stands for Domain Name System."),
        ("What does TCP/IP stand for?", "TCP/IP stands for Transmission Control Protocol / Internet Protocol."),
        ("What is a Git commit?", "A Git commit records a snapshot of staged changes in a repository's history."),
        ("What does git clone do?", "The git clone command creates a local copy of a remote Git repository."),
        ("What does git pull do?", "The git pull command fetches updates from a remote repository and merges them into the current branch."),
        ("What does git push do?", "The git push command uploads local repository commits to a remote repository."),
        ("What is a Python set?", "A Python set is an unordered collection of unique elements."),
        ("What is a Python dictionary?", "A Python dictionary is a mutable mapping storing key-value pairs."),
        ("What does len() do in Python?", "The len() function returns the number of items in an object such as a list, string, or dictionary."),
        ("What does range(5) produce in Python?", "range(5) generates the sequence of integers 0, 1, 2, 3, 4."),
        ("What keyword handles exceptions in Python?", "Python handles exceptions using try and except blocks."),
        ("What keyword creates an anonymous function in Python?", "The lambda keyword creates small anonymous functions in Python."),
        ("What does pip do in Python?", "pip is the standard package manager used to install and manage Python libraries."),
        ("What is a virtual environment in Python?", "A virtual environment is an isolated Python directory that keeps project dependencies separate."),
        ("What is a compiler?", "A compiler translates an entire source code program into machine code before execution."),
        ("What is an interpreter?", "An interpreter executes program instructions directly, translating code line by line at runtime."),
        ("What is a deadlock in operating systems?", "A deadlock occurs when processes wait in a circular chain for resources held by one another."),
        ("What is dynamic programming?", "Dynamic programming solves complex problems by breaking them into overlapping subproblems and storing results via memoization."),
        ("What is a primary key in SQL?", "A primary key uniquely identifies each row in a SQL database table."),
        ("What is a foreign key in SQL?", "A foreign key is a column that references the primary key of another table to link records."),
        ("What is Docker?", "Docker is a platform for packaging applications and their dependencies into isolated containers."),
        ("What is Kubernetes?", "Kubernetes is an open-source orchestration system for automating container deployment and scaling."),
        ("What is UTF-8?", "UTF-8 is a variable-width character encoding capable of representing all Unicode characters."),
        ("What is base-2 number system called?", "The base-2 number system is called binary."),
        ("What is base-16 number system called?", "The base-16 number system is called hexadecimal."),
        ("How many bits are in a byte?", "There are 8 bits in one byte."),
        ("How many bytes are in a kilobyte (binary)?", "In binary measurement (kibibyte), there are 1024 bytes."),
    ]
    for p, r in cs_facts:
        lessons.append({"prompt": p, "response": r})

    # 5. History, Philosophy, Math Concepts & AI
    misc_facts = [
        ("When did World War I begin?", "World War I began in July 1914."),
        ("In what year was the Declaration of Independence signed?", "The United States Declaration of Independence was adopted on July 4, 1776."),
        ("Who invented the movable-type printing press in Europe?", "Johannes Gutenberg invented the movable-type printing press in Europe around 1440."),
        ("When did the Berlin Wall fall?", "The Berlin Wall fell on November 9, 1989."),
        ("When did the French Revolution begin?", "The French Revolution began in 1789."),
        ("Who was the first woman to win a Nobel Prize?", "Marie Curie was the first woman to win a Nobel Prize, awarded in Physics in 1903."),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa during the Italian Renaissance."),
        ("Who invented the telephone?", "Alexander Graham Bell was awarded the first patent for the practical telephone in 1876."),
        ("Who achieved the first powered airplane flight?", "The Wright brothers, Orville and Wilbur Wright, achieved the first powered airplane flight in 1903."),
        ("When did the Titanic sink?", "The RMS Titanic sank on April 15, 1912."),
        ("What ancient civilization built the pyramids of Giza?", "Ancient Egypt built the pyramids of Giza during the Old Kingdom."),
        ("What ancient civilization developed democracy in Athens?", "Ancient Greece developed early direct democracy in the city-state of Athens."),
        ("Who was the Macedonian king who conquered the Persian Empire?", "Alexander the Great was the Macedonian king who conquered the Persian Empire."),
        ("When did the Roman Empire fall in the West?", "The Western Roman Empire traditionally fell in 476 AD."),
        ("What trade route connected China and the Mediterranean?", "The Silk Road was the ancient network of trade routes connecting China and the Mediterranean."),
        ("Who sailed across the Atlantic in 1492?", "Christopher Columbus sailed across the Atlantic Ocean in 1492."),
        ("Who led the Indian independence movement with nonviolence?", "Mahatma Gandhi led India's independence movement through nonviolent civil disobedience."),
        ("In what year did India gain independence?", "India gained independence on August 15, 1947."),
        ("Who was the first human in space?", "Soviet cosmonaut Yuri Gagarin became the first human in space in 1961."),
        ("In what year was the Soviet Union dissolved?", "The Soviet Union was formally dissolved in December 1991."),
        ("Who created the World Wide Web?", "Tim Berners-Lee invented the World Wide Web in 1989 at CERN."),
        ("When was the United Nations founded?", "The United Nations was founded in 1945 following World War II."),
        ("What is stoicism?", "Stoicism is a philosophy teaching virtue, reason, and focusing on what lies within our control."),
        ("What is empiricism?", "Empiricism is the philosophical view that knowledge comes primarily from sensory experience and observation."),
        ("What is rationalism?", "Rationalism is the view that reason and logic are the primary sources of knowledge."),
        ("What is deontology?", "Deontology is an ethical theory, associated with Immanuel Kant, grounded in moral duty and rules."),
        ("What is virtue ethics?", "Virtue ethics, rooted in Aristotle, emphasizes moral character and cultivating virtues."),
        ("What is a syllogism?", "A syllogism is a deductive logical argument with two premises leading to a necessary conclusion."),
        ("What is falsifiability in science?", "Proposed by Karl Popper, falsifiability means a scientific theory must be testable and potentially disproven."),
        ("What is the sum of angles in a triangle?", "The interior angles of any Euclidean triangle always sum to 180 degrees."),
        ("What is 2 to the power of 10?", "2 to the power of 10 equals 1024."),
        ("What is the only even prime number?", "2 is the only even prime number."),
        ("What is artificial intelligence?", "Artificial intelligence is the field of building machines and software capable of performing tasks that typically require human intelligence."),
        ("What is machine learning?", "Machine learning is a branch of AI where algorithms learn patterns from data to make predictions."),
        ("What is a neural network?", "A neural network is a computing model of interconnected layers of artificial neurons and weights."),
        ("What is a transformer model?", "A transformer is a deep learning architecture that uses self-attention mechanisms to process sequences."),
        ("What is tokenization in NLP?", "Tokenization is the process of splitting text into smaller units called tokens for language models."),
        ("What is gradient descent?", "Gradient descent is an optimization algorithm that updates model weights to minimize a loss function."),
        ("What is overfitting in machine learning?", "Overfitting occurs when a model memorizes training data too closely and fails to generalize to new data."),
    ]
    for p, r in misc_facts:
        lessons.append({"prompt": p, "response": r})

    # 6. Unit conversions
    for km in range(1, 11):
        lessons.append({
            "prompt": f"How many meters are in {km} kilometers?",
            "response": f"There are {km * 1000} meters in {km} kilometers."
        })
    for hrs in range(1, 11):
        lessons.append({
            "prompt": f"How many minutes are in {hrs} hours?",
            "response": f"There are {hrs * 60} minutes in {hrs} hours."
        })
    for days in range(1, 11):
        lessons.append({
            "prompt": f"How many hours are in {days} days?",
            "response": f"There are {days * 24} hours in {days} days."
        })

    return lessons


def main():
    merged: List[Dict[str, str]] = []
    seen = set()

    for path in (ROOT / "data" / "kain_instruct_corpus.json", ROOT / "data" / "ai_teacher_corpus.json"):
        if path.exists():
            items = json.loads(path.read_text(encoding="utf-8"))
            for item in items:
                p = item.get("prompt", "").strip()
                r = item.get("response", "").strip()
                if p and r and p not in seen:
                    seen.add(p)
                    merged.append({"prompt": p, "response": r})

    for item in build_encyclopedic_lessons():
        p = item["prompt"].strip()
        r = item["response"].strip()
        if p and r and p not in seen:
            seen.add(p)
            merged.append({"prompt": p, "response": r})

    OUT_FILE.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Unified curriculum built: {len(merged)} unique pairs -> {OUT_FILE}")


if __name__ == "__main__":
    main()
