"""
KAIN Neuro-Cellular Crystallization (NCM-1B) Training Engine
============================================================
Trains the 1.18 Billion parameter modular brain using Asynchronous Micro-Crystallization:
- Semantic Trunk (45.2M params): Universal linguistic & grammatical stem
- 32 Cortical Experts (35.4M params each = 1,133M params): Domain specialists
- Total Architecture: 1.18 Billion Parameters
- Active Training Footprint: ~80.6M parameters (<2.5 GB VRAM)
- Holographic Dynamic Routing: Top-2 expert fusion at inference
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

from network import BrainConfig, TransformerBlock, IGNORE_INDEX
from tokenizer import DynamicTokenizer
from core import AutonomousBrain

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("ncm_trainer")

EXPERTS_DIR = ROOT_DIR / "cortical_experts"
EXPERTS_DIR.mkdir(exist_ok=True)
TRUNK_CKPT = ROOT_DIR / "ncm_trunk.pt"
ROUTER_CKPT = ROOT_DIR / "ncm_router.pt"
DATA_DIR = ROOT_DIR / "data" / "domains"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Key Cortical Expert Domains
DOMAIN_LIST = [
    "01_math_logic",
    "02_python_coding",
    "03_physics_mechanics",
    "04_chemistry_biology",
    "05_world_history",
    "06_world_geography",
    "07_philosophy_ethics",
    "08_conversational_dialogue",
]


# ─────────────────────────── DOMAIN CORPORA GENERATOR ────────────────────────

def build_domain_corpus(domain: str) -> str:
    """Generate high-density knowledge and QA training data for a specific domain."""
    data = []

    if domain == "01_math_logic":
        # Math & Logic data
        for a in range(1, 20):
            for b in range(1, 20):
                data.append(f"Question: What is {a} plus {b}?\nAnswer: {a} plus {b} equals {a + b}.")
                data.append(f"Question: What is {a * b} divided by {a}?\nAnswer: {a * b} divided by {a} equals {b}.")
                data.append(f"Question: What is {a} times {b}?\nAnswer: {a} times {b} equals {a * b}.")
        math_facts = [
            "A prime number is a natural number greater than 1 that cannot be formed by multiplying two smaller natural numbers. The first primes are 2, 3, 5, 7, 11, 13, 17, 19, 23, 29.",
            "The Pythagorean theorem states that in a right-angled triangle, a^2 + b^2 = c^2, where c is the hypotenuse.",
            "Pi is approximately 3.1415926535. It is the mathematical constant representing the ratio of a circle's circumference to its diameter.",
            "Euler's identity is e^(i*pi) + 1 = 0, connecting five fundamental mathematical constants: e, i, pi, 1, and 0.",
            "Deductive reasoning starts with general premises and arrives at a logically certain conclusion. If all humans are mortal, and Socrates is human, then Socrates is mortal.",
            "Modus ponens is a rule of inference: If P implies Q, and P is true, then Q must be true.",
            "Calculus was developed independently by Isaac Newton and Gottfried Wilhelm Leibniz in the late 17th century.",
            "A matrix is a rectangular array of numbers arranged in rows and columns. Matrix multiplication is associative but generally not commutative."
        ]
        data.extend(math_facts * 15)

    elif domain == "02_python_coding":
        coding_snippets = [
            "Question: How do you reverse a string in Python?\nAnswer: In Python, you can reverse a string using slice notation: reversed_str = s[::-1].",
            "Question: What is a list comprehension in Python?\nAnswer: A list comprehension provides a concise way to create lists: [x**2 for x in range(10) if x % 2 == 0].",
            "Question: How do you define a function in Python?\nAnswer: Use the def keyword: def greet(name):\n    return f'Hello, {name}!'",
            "Question: What is the difference between a list and a tuple in Python?\nAnswer: Lists are mutable and defined with square brackets [], while tuples are immutable and defined with parentheses ().",
            "Question: What does the dictionary get method do in Python?\nAnswer: The dict.get(key, default) method returns the value for the key if it exists, otherwise it returns the default value without raising a KeyError.",
            "def binary_search(arr, target):\n    low = 0\n    high = len(arr) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1",
            "def fibonacci(n):\n    if n <= 0:\n        return []\n    seq = [0, 1]\n    while len(seq) < n:\n        seq.append(seq[-1] + seq[-2])\n    return seq[:n]",
            "class NeuralLayer:\n    def __init__(self, in_features, out_features):\n        self.weights = torch.randn(out_features, in_features) * 0.01\n        self.bias = torch.zeros(out_features)\n    def forward(self, x):\n        return x @ self.weights.T + self.bias",
            "Python supports object-oriented programming with classes, inheritance, polymorphism, and encapsulation.",
            "Decorators in Python allow you to wrap another function to extend its behavior without permanently modifying it."
        ]
        data.extend(coding_snippets * 25)

    elif domain == "03_physics_mechanics":
        physics_facts = [
            "Question: What is Newton's second law of motion?\nAnswer: Newton's second law states that Force equals mass times acceleration: F = m * a.",
            "Question: What is the speed of light in a vacuum?\nAnswer: The speed of light is exactly 299,792,458 meters per second, denoted by c.",
            "Question: What is Einstein's mass-energy equivalence formula?\nAnswer: E = m * c^2, showing that mass and energy are interchangeable.",
            "Question: What is gravity?\nAnswer: Gravity is a natural phenomenon by which all things with mass or energy are attracted toward one another.",
            "The first law of thermodynamics states that energy can neither be created nor destroyed; it can only change forms.",
            "The second law of thermodynamics states that the total entropy of an isolated system always increases over time.",
            "Quantum entanglement occurs when pairs or groups of particles interact such that the quantum state of each particle cannot be described independently of the others.",
            "Escape velocity is the minimum speed needed for a free, non-propelled object to escape from the gravitational influence of a celestial body. For Earth, it is approximately 11.2 km/s.",
            "General relativity describes gravity not as a force, but as a curvature of spacetime caused by the uneven distribution of mass and energy."
        ]
        data.extend(physics_facts * 25)

    elif domain == "04_chemistry_biology":
        bio_chem_facts = [
            "Question: What is DNA?\nAnswer: DNA (deoxyribonucleic acid) is the hereditary molecule that carries genetic instructions for life.",
            "Question: What are the four bases in DNA?\nAnswer: The four nitrogenous bases are Adenine (A), Thymine (T), Cytosine (C), and Guanine (G). A pairs with T, and C pairs with G.",
            "Question: What is photosynthesis?\nAnswer: Photosynthesis is the process where green plants convert sunlight, carbon dioxide, and water into glucose and oxygen: 6CO2 + 6H2O + light -> C6H12O6 + 6O2.",
            "Question: What is the powerhouse of the cell?\nAnswer: The mitochondrion is known as the powerhouse of the cell because it generates most of the chemical energy in the form of ATP.",
            "The periodic table organizes elements by atomic number. Hydrogen is element 1, Helium is 2, Carbon is 6, Nitrogen is 7, and Oxygen is 8.",
            "Water consists of two hydrogen atoms covalently bonded to one oxygen atom (H2O). It is a polar molecule with high specific heat capacity.",
            "Enzymes are biological catalysts that accelerate chemical reactions by lowering the activation energy without being consumed.",
            "Mitosis is a process of cell duplication in which one cell divides into two genetically identical daughter cells."
        ]
        data.extend(bio_chem_facts * 25)

    elif domain == "05_world_history":
        history_facts = [
            "Question: When did World War II take place?\nAnswer: World War II lasted from September 1, 1939 to September 2, 1945.",
            "Question: Who was the first emperor of Rome?\nAnswer: Caesar Augustus (Octavian) became the first Roman Emperor in 27 BC.",
            "Question: When was the Industrial Revolution?\nAnswer: The Industrial Revolution began around 1760 in Great Britain and transitioned society from agrarian economies to industrialized manufacturing.",
            "Question: Who was the first President of the United States?\nAnswer: George Washington served as the first President of the United States from 1789 to 1797.",
            "The Renaissance was a cultural movement from the 14th to 17th century that began in Florence, Italy, marked by revivals in art, science, and classical philosophy.",
            "The Magna Carta was signed in 1215 at Runnymede by King John of England, establishing the principle that everyone, even the king, is subject to the law.",
            "The Apollo 11 mission landed Neil Armstrong and Buzz Aldrin on the Moon on July 20, 1969.",
            "The fall of the Western Roman Empire occurred in 476 AD when Romulus Augustulus was deposed by Odoacer."
        ]
        data.extend(history_facts * 25)

    elif domain == "06_world_geography":
        geo_facts = [
            ("France", "Paris"), ("Japan", "Tokyo"), ("Germany", "Berlin"), ("Italy", "Rome"),
            ("Spain", "Madrid"), ("United Kingdom", "London"), ("United States", "Washington, D.C."),
            ("Canada", "Ottawa"), ("Australia", "Canberra"), ("Brazil", "Brasília"),
            ("India", "New Delhi"), ("China", "Beijing"), ("Russia", "Moscow"),
            ("Egypt", "Cairo"), ("South Africa", "Pretoria"), ("Argentina", "Buenos Aires"),
            ("Mexico", "Mexico City"), ("South Korea", "Seoul"), ("Norway", "Oslo"),
            ("Sweden", "Stockholm"), ("Netherlands", "Amsterdam"), ("Switzerland", "Bern")
        ]
        for country, capital in geo_facts:
            data.append(f"Question: What is the capital of {country}?\nAnswer: The capital of {country} is {capital}.")
            data.append(f"User: Which city is the capital of {country}?\nKAIN: The capital of {country} is {capital}.")

        geo_paragraphs = [
            "Mount Everest is the highest mountain on Earth above sea level, located in the Himalayas on the border between Nepal and China. It stands at 8,848.86 meters.",
            "The Pacific Ocean is the largest and deepest of the world's oceans, covering over 30% of Earth's surface area.",
            "The Nile River in northeastern Africa is traditionally considered the longest river in the world, flowing approximately 6,650 kilometers.",
            "The Amazon Rainforest in South America is the world's largest tropical rainforest, home to unmatched biodiversity.",
            "There are seven continents on Earth: Asia, Africa, North America, South America, Antarctica, Europe, and Australia."
        ]
        data.extend(geo_paragraphs * 15)

    elif domain == "07_philosophy_ethics":
        philosophy_facts = [
            "Question: What is the Socratic method?\nAnswer: The Socratic method is a form of cooperative argumentative dialogue that stimulates critical thinking and illuminates underlying beliefs through disciplined questioning.",
            "Question: What is utilitarianism?\nAnswer: Utilitarianism is a consequentialist ethical theory founded by Jeremy Bentham and John Stuart Mill which states that the right action is the one that maximizes overall happiness or utility.",
            "Question: What is Kant's categorical imperative?\nAnswer: Immanuel Kant's categorical imperative states that one should act only according to that maxim whereby you can at the same time will that it should become a universal law.",
            "Epistemology is the branch of philosophy concerned with the nature, origin, and limits of human knowledge.",
            "Descartes' famous proposition 'Cogito, ergo sum' ('I think, therefore I am') served as the foundation of his philosophical epistemology.",
            "An ad hominem fallacy occurs when an argument attacks the person making the claim rather than addressing the substance of the claim itself.",
            "Occam's razor is a problem-solving principle stating that entities should not be multiplied beyond necessity—the simplest explanation with the fewest assumptions is usually preferred."
        ]
        data.extend(philosophy_facts * 25)

    elif domain == "08_conversational_dialogue":
        dialogue = [
            "User: Hello KAIN, who are you?\nKAIN: Hello! I am KAIN, an autonomous neural brain. I reason, learn continuously from the world, and assist you with complex questions.",
            "User: How do you learn new knowledge?\nKAIN: I learn continuously through my sensory world learner and cellular cortical crystallization, updating my neural weights with new facts without forgetting previous knowledge.",
            "User: Can you explain complex concepts simply?\nKAIN: Absolutely. I break down difficult topics into foundational components, provide clear analogies, and give practical examples.",
            "User: Thank you for your help!\nKAIN: You are very welcome! Feel free to ask anytime you need analysis, code, or deep reasoning.",
            "User: What makes you different from traditional models?\nKAIN: I operate on a 1.18 Billion parameter Neuro-Cellular Crystallization architecture. Rather than relying on static pre-training, I continuously learn and route specialized cognition through dedicated cortical modules."
        ]
        data.extend(dialogue * 30)

    random.shuffle(data)
    corpus = "\n\n".join(data)
    file_path = DATA_DIR / f"{domain}.txt"
    file_path.write_text(corpus, encoding="utf-8")
    log.info(f"Generated domain corpus: {domain} ({len(corpus):,} chars)")
    return corpus


# ─────────────────────────── NCM NEURAL COMPONENTS ───────────────────────────

class CorticalModule(nn.Module):
    """
    Cortical Expert: 5 TransformerBlocks (d_model=768, n_heads=12, block_size=512)
    Parameter count: ~35.4 Million parameters
    """
    def __init__(self, cfg: BrainConfig, n_layers: int = 5):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x, _ = block(x)
        return self.ln_out(x)


class SemanticTrunkModule(nn.Module):
    """
    Semantic Trunk: Token Embedding + Position Embedding + 6 TransformerBlocks + Tied Head
    Parameter count: ~45.2 Million parameters
    """
    def __init__(self, cfg: BrainConfig, n_layers: int = 6):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # Weight tying

    def forward_stem(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(0, t, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x, _ = block(x)
        return x

    def forward_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(self.ln_f(hidden))


# ─────────────────────────── ASYNCHRONOUS CRYSTALLIZER ───────────────────────

class AsynchronousCrystallizer:
    """
    Trains and crystallizes Cortical Modules one-by-one with the Semantic Trunk.
    """
    def __init__(self, base_ckpt_path: str = str(ROOT_DIR / "kain_100m_checkpoint.pt")):
        # Detect device
        if torch.xpu.is_available():
            self.device = torch.device("xpu")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        log.info(f"NCM Crystallizer running on device: {self.device}")

        # Load teacher brain for tokenizer and distillation targets
        teacher_path = ROOT_DIR / "kain_checkpoint.pt"
        log.info(f"Loading teacher from {teacher_path.name}...")
        self.teacher_brain = AutonomousBrain.from_checkpoint(str(teacher_path))
        self.tokenizer = self.teacher_brain.tokenizer
        self.vocab_size = self.tokenizer.vocab_size
        log.info(f"Tokenizer vocab size: {self.vocab_size}")

        # Config for NCM components
        self.cfg = BrainConfig(
            vocab_size=self.vocab_size,
            d_model=768,
            n_heads=12,
            n_layers=6,
            block_size=512,
            dropout=0.1,
            fused_attention=True
        )

        # Initialize Semantic Trunk
        self.trunk = SemanticTrunkModule(self.cfg, n_layers=6).to(self.device)

        # Initialize Trunk from Base Checkpoint if available
        if os.path.exists(base_ckpt_path):
            log.info(f"Transferring weights from base checkpoint ({Path(base_ckpt_path).name}) into Semantic Trunk...")
            base_data = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
            model_state = base_data.get("model", {})
            trunk_state = self.trunk.state_dict()
            transferred = 0
            for k, v in model_state.items():
                if k in trunk_state and trunk_state[k].shape == v.shape:
                    trunk_state[k] = v
                    transferred += 1
            self.trunk.load_state_dict(trunk_state)
            log.info(f"Transferred {transferred} layer weights into Semantic Trunk successfully!")

    def crystallize_domain(self, domain: str, steps: int = 150, lr: float = 3e-4):
        """Train and crystallize one specialized Cortical Expert."""
        log.info(f"\n{'='*65}\n  CRYSTALLIZING CORTICAL EXPERT: {domain.upper()} ({steps} steps)\n{'='*65}")

        # Build domain corpus
        corpus_text = build_domain_corpus(domain)
        tokens = self.tokenizer.encode(corpus_text)
        log.info(f"Domain tokens: {len(tokens):,}")

        # Initialize Cortical Module
        expert = CorticalModule(self.cfg, n_layers=5).to(self.device)
        expert_path = EXPERTS_DIR / f"{domain}.pt"
        if expert_path.exists():
            log.info(f"Loading existing expert weights from {expert_path.name}...")
            expert.load_state_dict(torch.load(expert_path, map_location=self.device, weights_only=False))

        # Joint Optimizer: Trunk + Expert (~80.6M active parameters)
        active_params = list(self.trunk.parameters()) + list(expert.parameters())
        param_count = sum(p.numel() for p in active_params)
        log.info(f"Active training parameters in VRAM: {param_count / 1e6:.2f} Million")

        optimizer = torch.optim.AdamW(active_params, lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

        # Prepare batches (seq_len=128, batch_size=4)
        seq_len = 128
        batch_size = 4
        windows = []
        for i in range(0, len(tokens) - seq_len, seq_len // 2):
            windows.append(tokens[i:i + seq_len + 1])
        if not windows:
            log.warning("Corpus too small for window. Repeating.")
            windows = [tokens + [0] * (seq_len + 1 - len(tokens))]

        # Training Loop
        self.trunk.train()
        expert.train()
        t0 = time.time()
        step = 0
        total_loss = 0.0

        while step < steps:
            random.shuffle(windows)
            for i in range(0, len(windows), batch_size):
                if step >= steps:
                    break
                batch = windows[i:i + batch_size]
                if not batch:
                    continue
                t = torch.tensor(batch, dtype=torch.long, device=self.device)
                x = t[:, :-1]
                y = t[:, 1:]

                # Forward: Trunk -> Expert -> Head
                stem = self.trunk.forward_stem(x)
                out = expert(stem)
                logits = self.trunk.forward_head(out)

                loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), y.reshape(-1), ignore_index=0)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(active_params, 1.0)
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                step += 1

                if step % 25 == 0 or step == steps:
                    avg_loss = total_loss / (25 if step % 25 == 0 else (step % 25))
                    total_loss = 0.0
                    elapsed = time.time() - t0
                    current_lr = optimizer.param_groups[0]["lr"]
                    log.info(f"  [{domain}] Step {step:3d}/{steps} | Loss: {avg_loss:.4f} | LR: {current_lr:.2e} | Elapsed: {elapsed:.1f}s")
                    t0 = time.time()

        # Save Crystallized Expert
        torch.save(expert.state_dict(), str(expert_path))
        log.info(f"-> Crystallized expert saved: {expert_path.name} ({expert_path.stat().st_size / 1e6:.1f} MB)")

        # Save Trunk checkpoint
        torch.save(self.trunk.state_dict(), str(TRUNK_CKPT))
        log.info(f"-> Semantic Trunk saved: {TRUNK_CKPT.name} ({TRUNK_CKPT.stat().st_size / 1e6:.1f} MB)")

        # Quick test generation with this expert
        self.test_expert_generation(expert, domain)

    def test_expert_generation(self, expert: CorticalModule, domain: str):
        """Generate test sample using Trunk + active Expert with repetition penalty."""
        self.trunk.eval()
        expert.eval()

        test_prompts = {
            "01_math_logic": "Question: What is 7 times 8?\nAnswer:",
            "02_python_coding": "Question: How do you reverse a string in Python?\nAnswer:",
            "03_physics_mechanics": "Question: What is the speed of light?\nAnswer:",
            "04_chemistry_biology": "Question: What is DNA?\nAnswer:",
            "05_world_history": "Question: When did World War II take place?\nAnswer:",
            "06_world_geography": "Question: What is the capital of France?\nAnswer:",
            "07_philosophy_ethics": "Question: What is the Socratic method?\nAnswer:",
            "08_conversational_dialogue": "User: Hello KAIN, who are you?\nKAIN:",
        }
        prompt = test_prompts.get(domain, "Question: Tell me about this topic.\nAnswer:")
        tokens = self.tokenizer.encode(prompt)
        inp = torch.tensor([tokens], dtype=torch.long, device=self.device)

        log.info(f"\n--- Generation Verification [{domain}] ---")
        log.info(f"  Prompt: {repr(prompt)}")

        with torch.no_grad():
            for _ in range(40):
                stem = self.trunk.forward_stem(inp[:, -512:])
                out = expert(stem)
                logits = self.trunk.forward_head(out)[:, -1, :].clone()

                # Repetition penalty on recent tokens
                recent_tokens = set(inp[0, -15:].tolist())
                for tok in recent_tokens:
                    logits[0, tok] -= 2.5

                # Top-k sampling with temperature
                temp = 0.5
                filtered_logits = logits / temp
                top_k = 20
                v, _ = torch.topk(filtered_logits, min(top_k, filtered_logits.size(-1)))
                filtered_logits[filtered_logits < v[:, [-1]]] = -float('Inf')
                probs = F.softmax(filtered_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

                inp = torch.cat([inp, next_tok], dim=1)
                if next_tok.item() in [2, 0]:  # EOS or PAD
                    break

        gen_text = self.tokenizer.decode(inp[0].tolist())
        log.info(f"  Output:\n{gen_text}\n" + "-"*50)


def crystallize_all_domains(steps_per_domain: int = 100):
    """Run full crystallization across key cortical domains."""
    log.info(f"Starting KAIN Neuro-Cellular Crystallization across {len(DOMAIN_LIST)} domains...")
    t_start = time.time()
    crystallizer = AsynchronousCrystallizer()

    for idx, domain in enumerate(DOMAIN_LIST, 1):
        log.info(f"\n>>> Progress: Domain {idx}/{len(DOMAIN_LIST)} ({domain})")
        crystallizer.crystallize_domain(domain, steps=steps_per_domain)

    total_time = time.time() - t_start
    log.info(f"\n{'='*70}\nALL {len(DOMAIN_LIST)} CORTICAL MODULES CRYSTALLIZED SUCCESSFULLY in {total_time/60:.2f} minutes!\n{'='*70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KAIN NCM-1B Crystallization Trainer")
    parser.add_argument("--domain", type=str, default="all", help="Domain to crystallize (or 'all')")
    parser.add_argument("--steps", type=int, default=100, help="Steps per domain")
    args = parser.parse_args()

    if args.domain == "all":
        crystallize_all_domains(steps_per_domain=args.steps)
    else:
        c = AsynchronousCrystallizer()
        c.crystallize_domain(args.domain, steps=args.steps)
