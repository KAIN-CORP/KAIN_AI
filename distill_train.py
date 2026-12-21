"""
KAIN Curriculum Distillation Chain (CDC) Trainer
=================================================
Novel approach: Teacher (5.5M, trained) → distill into Student (86M, untrained)

Steps:
  1. Download WikiText-103 for real language data (~103M tokens)
  2. Generate synthetic aligned pairs from teacher model
  3. Train student with:
       - Cross-entropy on real Wikipedia text  (60% loss weight)
       - KL-divergence distillation from teacher soft labels (40% weight)
  4. Curriculum phases: vocab → sentences → paragraphs → QA → reasoning
  5. Save checkpoint every 500 steps

Usage:
    python distill_train.py --phase all --steps 5000
    python distill_train.py --phase pretrain --steps 2000
    python distill_train.py --phase distill --steps 1000
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from core import AutonomousBrain
from tokenizer import DynamicTokenizer
from network import BrainConfig, BrainNetwork, IGNORE_INDEX
from state_manager import load_latest_pointer, save_latest_pointer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("distill")

BASE_DIR = Path(__file__).parent
TEACHER_CKPT = BASE_DIR / "kain_checkpoint.pt"
STUDENT_CKPT = BASE_DIR / "kain_100m_checkpoint.pt"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# ─────────────────────────── DATA PIPELINE ───────────────────────────────────

WIKITEXT_URL = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-raw-v1.zip"
WIKITEXT_LOCAL = DATA_DIR / "wikitext-103-raw-v1.zip"
WIKITEXT_TRAIN = DATA_DIR / "wikitext-103-raw" / "wiki.train.raw"
BOOKCORPUS_BACKUP = DATA_DIR / "bookcorpus_mini.txt"

# Real English corpus still served as plain text (WikiText's S3 zip now answers 301).
TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-valid.txt"
)
TINYSTORIES_LOCAL = DATA_DIR / "tinystories_valid.txt"


def _progress_hook(count, block_size, total_size):
    pct = count * block_size * 100 // max(total_size, 1)
    mb = count * block_size / 1e6
    total_mb = total_size / 1e6
    print(f"\r  Downloading... {mb:.1f}/{total_mb:.1f} MB ({pct}%)", end="", flush=True)


def download_wikitext() -> Path:
    """Download WikiText-103 (~180MB zip, ~550MB extracted)."""
    if WIKITEXT_TRAIN.exists():
        log.info(f"WikiText-103 already downloaded: {WIKITEXT_TRAIN}")
        return WIKITEXT_TRAIN

    log.info("Downloading WikiText-103 (103M tokens of real Wikipedia text)...")
    log.info(f"URL: {WIKITEXT_URL}")

    try:
        urllib.request.urlretrieve(WIKITEXT_URL, WIKITEXT_LOCAL, reporthook=_progress_hook)
        print()
        log.info("Extracting...")
        with zipfile.ZipFile(WIKITEXT_LOCAL, "r") as zf:
            zf.extractall(DATA_DIR)
        log.info(f"Extracted to {DATA_DIR / 'wikitext-103-raw'}")
        return WIKITEXT_TRAIN
    except Exception as e:
        log.warning(f"WikiText download failed: {e}")
        return None


def download_real_text() -> Optional[Path]:
    """Download a real English text corpus (plain .txt, nothing to unpack)."""
    if TINYSTORIES_LOCAL.exists() and TINYSTORIES_LOCAL.stat().st_size > 1_000_000:
        log.info(
            f"Real corpus already downloaded: {TINYSTORIES_LOCAL} "
            f"({TINYSTORIES_LOCAL.stat().st_size/1e6:.1f} MB)"
        )
        return TINYSTORIES_LOCAL

    log.info(f"Downloading real English corpus: {TINYSTORIES_URL}")
    try:
        urllib.request.urlretrieve(TINYSTORIES_URL, TINYSTORIES_LOCAL, reporthook=_progress_hook)
        print()
        log.info(
            f"Downloaded {TINYSTORIES_LOCAL.stat().st_size/1e6:.1f} MB "
            f"-> {TINYSTORIES_LOCAL}"
        )
        return TINYSTORIES_LOCAL
    except Exception as e:
        log.warning(f"Real corpus download failed: {e}")
        return None


def generate_synthetic_corpus() -> Path:
    """
    Generate a synthetic training corpus from curated knowledge.
    This is the fallback if WikiText download fails.
    Returns path to generated text file.
    """
    out = DATA_DIR / "synthetic_corpus.txt"
    if out.exists() and out.stat().st_size > 500_000:
        log.info(f"Synthetic corpus exists ({out.stat().st_size/1e6:.1f} MB)")
        return out

    log.info("Generating synthetic corpus from curated knowledge...")

    # Rich knowledge base across domains
    topics = {
        "science": [
            "Physics is the natural science that studies matter, its fundamental constituents, its motion and behavior through space and time, and the related entities of energy and force.",
            "Chemistry is the scientific study of the properties and behavior of matter. It is a natural science that covers the elements that make up matter to the compounds composed of atoms, molecules and ions.",
            "Biology is the scientific study of life. It is a natural science with a broad scope but has several unifying themes that tie it together as a single, coherent field.",
            "Mathematics is an area of knowledge that includes the topics of numbers, formulas and related structures, shapes and the spaces in which they are contained, and quantities and their changes.",
            "Astronomy is a natural science that studies celestial objects and phenomena. It uses mathematics, physics, and chemistry in order to explain their origin and evolution.",
            "The speed of light in vacuum is approximately 299,792,458 meters per second, often approximated as 3 times 10 to the power 8 meters per second.",
            "Gravity is a fundamental force that attracts objects with mass toward each other. On Earth, gravity gives weight to physical objects.",
            "DNA stands for deoxyribonucleic acid. It is the molecule that carries genetic information for the development and functioning of living organisms.",
            "The periodic table of elements organizes all known chemical elements by their atomic number, electron configuration, and recurring chemical properties.",
            "Quantum mechanics is a fundamental theory in physics that provides a description of the physical properties of nature at the scale of atoms and subatomic particles.",
            "The theory of relativity, developed by Albert Einstein, consists of two theories: special relativity and general relativity.",
            "Evolution by natural selection is the central theory of modern biology, proposed by Charles Darwin in his 1859 work On the Origin of Species.",
            "The Big Bang theory is the prevailing cosmological model explaining the existence of the observable universe from the earliest known periods through its subsequent large-scale evolution.",
            "Cells are the basic structural and functional unit of all living organisms. Some organisms, such as bacteria, are unicellular, while others, such as humans, are multicellular.",
            "Energy cannot be created or destroyed, only converted from one form to another. This is the law of conservation of energy, also known as the first law of thermodynamics.",
        ],
        "history": [
            "The ancient Egyptians built the pyramids as tombs for their pharaohs and queens. The pyramids were built over many decades by thousands of workers.",
            "The Roman Empire was one of the largest empires in ancient history. At its height, it encompassed most of Europe, North Africa, and parts of the Middle East.",
            "The Renaissance was a period of European cultural, artistic, political and scientific rebirth after the Middle Ages. It began in Italy in the 14th century.",
            "The Industrial Revolution was the transition to new manufacturing processes in Great Britain, continental Europe, and the United States, in the period from about 1760 to 1840.",
            "World War I lasted from 1914 to 1918. It involved most of the world's great powers and resulted in the deaths of millions of soldiers and civilians.",
            "World War II was a global war that lasted from 1939 to 1945. It involved the vast majority of the world's countries and was the deadliest conflict in human history.",
            "The Space Age began in 1957 when the Soviet Union launched Sputnik 1, the first artificial Earth satellite. This event started a space race between the superpowers.",
            "The Internet was developed from ARPANET, a network created by the United States Department of Defense in the 1960s. The World Wide Web was invented by Tim Berners-Lee in 1989.",
            "Ancient Greece was a civilization that dominated much of the Mediterranean world. Greek culture had a powerful influence on the Roman Empire and on the foundations of Western civilization.",
            "The Silk Road was an ancient network of trade routes that connected the East and West. It was central to cultural interaction through regions of the Asian continent.",
        ],
        "technology": [
            "Artificial intelligence is intelligence demonstrated by machines, as opposed to natural intelligence displayed by animals including humans.",
            "Machine learning is a method of data analysis that automates analytical model building, based on the idea that systems can learn from data, identify patterns and make decisions.",
            "Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning.",
            "The Python programming language is known for its simplicity and readability. It is widely used in web development, data science, artificial intelligence, and automation.",
            "A computer processor, or CPU, is the electronic circuitry that executes instructions comprising a computer program. It performs basic arithmetic, logic, controlling, and input/output operations.",
            "Cloud computing is the on-demand availability of computer system resources, especially data storage and computing power, without direct active management by the user.",
            "Blockchain is a system of recording information in a way that makes it difficult or impossible to change, hack, or cheat the system. It is essentially a digital ledger of transactions.",
            "5G is the fifth generation technology standard for cellular networks. It promises significantly faster data download and upload speeds than previous generations.",
            "Robotics is an interdisciplinary branch of computer science and engineering. Robotics involves the design, construction, operation, and use of robots.",
            "Cybersecurity is the practice of protecting systems, networks, and programs from digital attacks. These cyberattacks are usually aimed at accessing, changing, or destroying sensitive information.",
            "An algorithm is a finite sequence of well-defined instructions used to solve a class of problems or to perform a computation. Algorithms form the basis of all computer programming.",
            "A database is an organized collection of structured information or data, typically stored electronically in a computer system. Databases are controlled by a database management system.",
        ],
        "geography": [
            "Africa is the world's second-largest and second-most populous continent. It covers 30.3 million square kilometers including adjacent islands.",
            "Asia is the largest and most populous continent on Earth. It covers an area of 44.6 million square kilometers and contains about 4.7 billion people.",
            "The Amazon River in South America is the world's largest river by discharge volume of water. It runs through the Amazon rainforest, the world's largest tropical rainforest.",
            "Mount Everest is Earth's highest mountain above sea level, located in the Mahalangur Himal sub-range of the Himalayas. It stands 8,848.86 meters above sea level.",
            "The Pacific Ocean is the largest and deepest ocean on Earth. It covers more than 165 million square kilometers and has an average depth of 4,000 meters.",
            "Paris is the capital and most populous city of France. It is a major European city and a global center for art, fashion, gastronomy and culture.",
            "Tokyo is the capital and largest city of Japan. It is the world's most populous metropolitan area, with over 37 million residents.",
            "New York City is the most populous city in the United States. It is a global city and financial center, home to the United Nations headquarters.",
            "The Sahara is the world's largest hot desert, covering most of North Africa. At over 9 million square kilometers, it is the third largest desert overall after Antarctica and the Arctic.",
            "The Great Wall of China is a series of fortifications built along the historical northern borders of ancient Chinese states and Imperial China. It stretches thousands of kilometers.",
        ],
        "language_and_reasoning": [
            "Language is a structured system of communication. The structure of a language is its grammar and the free components are its vocabulary.",
            "Logic is the study of correct reasoning. Logic includes both formal and informal logic. Formal logic is the study of deductively valid inferences.",
            "An argument is a series of sentences, statements, or propositions where some are premises and one is the conclusion.",
            "Critical thinking is the analysis of available facts, evidence, observations, and arguments in order to form a judgement.",
            "Reading comprehension is the ability to process written text, understand its meaning, and to integrate with what the reader already knows.",
            "Grammar refers to the set of rules that allow us to combine words in a language into larger units. The basic unit of language is a sentence.",
            "Vocabulary is defined as the words of a language, including words' definitions. Learning vocabulary is a central task in learning a new language.",
            "Philosophy is the systematized study of general and fundamental questions, such as those about existence, reason, knowledge, values, mind, and language.",
            "Ethics or moral philosophy is a branch of philosophy that involves systematizing, defending, and recommending concepts of right and wrong behavior.",
            "A hypothesis is a proposed explanation made on the basis of limited evidence as a starting point for further investigation.",
        ],
        "mathematics": [
            "Addition is a mathematical operation that represents combining collections of objects together into a larger collection. For example, 2 + 3 = 5.",
            "Subtraction is a mathematical operation that represents the operation of removing objects from a collection. For example, 5 - 3 = 2.",
            "Multiplication is an arithmetic operation that is defined as the repeated addition of a number. For example, 4 multiplied by 3 equals 12.",
            "Division is a mathematical operation of distributing a group of things into equal parts. For example, 12 divided by 3 equals 4.",
            "A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself. The first few prime numbers are 2, 3, 5, 7, 11, 13.",
            "The Pythagorean theorem states that in a right-angled triangle, the square of the hypotenuse equals the sum of squares of the other two sides: a squared plus b squared equals c squared.",
            "Pi is the ratio of a circle's circumference to its diameter. It is approximately equal to 3.14159. Pi is an irrational number, meaning it cannot be expressed as a simple fraction.",
            "Algebra is the branch of mathematics dealing with symbols and the rules for manipulating those symbols. In algebra, variables represent numbers or quantities.",
            "Calculus is the mathematical study of continuous change. It has two major branches: differential calculus and integral calculus.",
            "Statistics is the discipline that concerns the collection, organization, analysis, interpretation, and presentation of data.",
            "Probability is the branch of mathematics concerning numerical descriptions of how likely an event is to occur. The probability of an event is a number between 0 and 1.",
            "A function is a relation between a set of inputs and a set of permissible outputs with the property that each input is related to exactly one output.",
        ],
        "conversational": [
            "Hello! How can I help you today? I am KAIN, an artificial intelligence assistant. I can answer questions, help with tasks, and have meaningful conversations.",
            "I understand your question. Let me think about this carefully and provide you with a thorough and accurate answer.",
            "That is an interesting question. The answer depends on several factors that I will explain step by step.",
            "KAIN stands for Knowledge Autonomous Intelligence Network. I am designed to learn and reason across many domains.",
            "I am always learning and improving. The more I interact, the better I become at understanding and responding to your needs.",
            "To answer your question directly: I process language by learning patterns from large amounts of text. This allows me to understand context and generate meaningful responses.",
            "Let me break this down for you. First, we need to understand the core concept. Then we can explore its applications and implications.",
            "Great question! This touches on a fundamental concept that many people find confusing. Let me clarify it step by step.",
            "I can help you with that. Here is what you need to know about this topic.",
            "The short answer is yes. The longer answer involves understanding why and how, which I am happy to explain in detail.",
        ]
    }

    qa_pairs = [
        ("What is the capital of France?", "The capital of France is Paris. Paris is a major European city and global center for art and culture."),
        ("What is the capital of Japan?", "The capital of Japan is Tokyo. Tokyo is the world's most populous metropolitan area with over 37 million residents."),
        ("What is the capital of the United States?", "The capital of the United States is Washington, D.C. It is located on the East Coast of the country."),
        ("What is 2 plus 2?", "2 plus 2 equals 4. This is a basic arithmetic fact."),
        ("What is 7 times 8?", "7 times 8 equals 56. Multiplication is repeated addition, so 7 times 8 means adding 7 eight times."),
        ("What is the speed of light?", "The speed of light in vacuum is approximately 299,792,458 meters per second, often rounded to 3 times 10 to the 8 meters per second."),
        ("Who invented the telephone?", "The telephone was invented by Alexander Graham Bell in 1876. It revolutionized long-distance communication."),
        ("What is DNA?", "DNA stands for deoxyribonucleic acid. It is the molecule that carries the genetic information in living organisms."),
        ("What is the largest planet in the solar system?", "Jupiter is the largest planet in our solar system. It is a gas giant more than 11 times the diameter of Earth."),
        ("How does the internet work?", "The internet is a global network of computers that communicate using standardized protocols. Data is transmitted in packets through routers to its destination."),
        ("What is machine learning?", "Machine learning is a subset of artificial intelligence where systems learn from data to improve their performance on tasks without being explicitly programmed."),
        ("What is gravity?", "Gravity is a fundamental force of nature that attracts objects with mass toward each other. It keeps planets in orbit and gives weight to physical objects on Earth."),
        ("What is photosynthesis?", "Photosynthesis is the process by which green plants and some other organisms use sunlight to synthesize nutrients from carbon dioxide and water."),
        ("What is the water cycle?", "The water cycle describes how water moves through Earth's systems: it evaporates from oceans and lakes, condenses into clouds, falls as precipitation, and flows back to the sea."),
        ("What is an atom?", "An atom is the smallest unit of ordinary matter that forms a chemical element. Every solid, liquid, gas, and plasma is composed of neutral or ionized atoms."),
        ("What is Python?", "Python is a high-level programming language known for its clear syntax and readability. It is widely used in data science, artificial intelligence, web development, and automation."),
        ("What is the theory of evolution?", "The theory of evolution, proposed by Charles Darwin, states that all species of organisms arise and develop through the natural selection of small, inherited variations that increase the ability to compete, survive, and reproduce."),
        ("What are prime numbers?", "Prime numbers are natural numbers greater than 1 that have no positive divisors other than 1 and themselves. Examples include 2, 3, 5, 7, 11, 13, 17, and 19."),
        ("What is the Pythagorean theorem?", "The Pythagorean theorem states that in any right-angled triangle, the square of the hypotenuse equals the sum of the squares of the other two sides: a squared plus b squared equals c squared."),
        ("What is artificial intelligence?", "Artificial intelligence is the simulation of human intelligence processes by machines, especially computer systems. These processes include learning, reasoning, and self-correction."),
        ("How large is the universe?", "The observable universe is estimated to be about 93 billion light-years in diameter. The entire universe may be much larger, potentially infinite."),
        ("What is the Amazon rainforest?", "The Amazon rainforest is the world's largest tropical rainforest, covering most of the Amazon basin in South America. It plays a crucial role in regulating Earth's climate."),
        ("What is democracy?", "Democracy is a form of government in which the people have the authority to deliberate and decide legislation or choose governing officials. It emphasizes equal political rights and majority rule."),
        ("What is the periodic table?", "The periodic table is a tabular arrangement of chemical elements organized by their atomic number, electron configuration, and recurring chemical properties."),
        ("How does a computer work?", "A computer works by processing instructions stored in its memory. The CPU fetches instructions, decodes them, and executes operations on data, producing output for display or storage."),
    ]

    reasoning_examples = [
        "If all mammals are warm-blooded, and dogs are mammals, then dogs are warm-blooded. This is an example of deductive reasoning.",
        "If it is raining outside, then the ground will be wet. We can observe that the ground is wet. However, this alone does not prove it was raining, since other causes are possible.",
        "To solve a problem, first understand what is being asked. Then identify what information you have. Next, determine what approach will lead from the information to the answer.",
        "Correlation does not imply causation. Just because two things happen together does not mean one causes the other.",
        "When evaluating information, consider the source. Is it reliable? Is it up to date? Does it have potential bias?",
        "An analogy compares two things that are alike in some ways. Using analogies helps explain complex ideas by relating them to familiar concepts.",
        "To verify an answer, check it against what you already know. Test it with examples. Consider whether it makes logical sense.",
        "Hypothesis testing involves proposing an explanation, then designing an experiment to test whether evidence supports or contradicts it.",
    ]

    log.info("Assembling synthetic corpus...")
    lines = []

    # Add knowledge paragraphs multiple times with variation
    for domain, sentences in topics.items():
        for _ in range(10):  # repeat each domain 10 times
            random.shuffle(sentences)
            block = " ".join(sentences[:random.randint(3, min(8, len(sentences)))])
            lines.append(f"\n\n## {domain.replace('_', ' ').title()}\n\n{block}\n")

    # Add QA pairs
    for q, a in qa_pairs * 20:  # repeat 20 times
        lines.append(f"\n\nQuestion: {q}\nAnswer: {a}\n")

    # Add reasoning
    for ex in reasoning_examples * 15:
        lines.append(f"\n\n{ex}\n")

    # Add continuous text paragraphs
    all_sents = [s for sents in topics.values() for s in sents]
    for _ in range(500):
        random.shuffle(all_sents)
        para = " ".join(all_sents[:random.randint(5, 15)])
        lines.append(f"\n\n{para}\n")

    random.shuffle(lines)
    corpus = "\n".join(lines)

    out.write_text(corpus, encoding="utf-8")
    log.info(f"Synthetic corpus: {len(corpus):,} chars, {out.stat().st_size/1e6:.2f} MB")
    return out


# ─────────────────────────── DISTILLATION TRAINER ───────────────────────────

class DistillTrainer:
    """
    Curriculum Distillation Chain:
    teacher (5.5M, trained) → student (86M)
    
    Loss = alpha * CE(student, tokens) + (1-alpha) * KL(student || teacher)
    """

    def __init__(
        self,
        teacher_path: str = str(TEACHER_CKPT),
        student_path: str = str(STUDENT_CKPT),
        alpha: float = 0.6,          # weight on real-data CE loss
        temperature: float = 3.0,    # distillation temperature
        lr: float = 3e-4,
        batch_size: int = 4,
        grad_accum: int = 8,         # effective batch = 32
        seq_len: int = 128,
        device: str = "auto",
    ):
        self.alpha = alpha
        self.temperature = temperature
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.seq_len = seq_len

        # Device
        if device == "auto":
            if torch.xpu.is_available():
                self.device = torch.device("xpu")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        log.info(f"Device: {self.device}")

        # Load teacher
        log.info("Loading teacher (KAIN-5.5M)...")
        self.teacher_brain = AutonomousBrain.from_checkpoint(teacher_path)
        self.teacher = self.teacher_brain.model.eval()
        # Freeze teacher completely
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher_device = torch.device("cpu")  # keep teacher on CPU to save VRAM
        self.teacher.to(self.teacher_device)
        log.info(f"  Teacher: {sum(p.numel() for p in self.teacher.parameters())/1e6:.2f}M params, vocab={self.teacher_brain.tokenizer.vocab_size}")

        # Auto-resume: if the configured checkpoint is missing, fall back to the
        # saved pointer so an interrupted run never restarts from zero.
        if not Path(student_path).exists():
            ptr = load_latest_pointer(student_path)
            ptr_ckpt = ptr.get("latest_checkpoint") or ""
            if ptr_ckpt and Path(ptr_ckpt).exists():
                log.info(f"Auto-resume: {student_path} missing, using {ptr_ckpt}")
                student_path = ptr_ckpt

        # Load student brain (use AutonomousBrain for checkpoint compatibility)
        log.info("Loading student (KAIN-100M)...")
        self.student_brain = AutonomousBrain.from_checkpoint(student_path)
        self.student = self.student_brain.model.train()
        self.student.to(self.device)
        log.info(f"  Student: {sum(p.numel() for p in self.student.parameters())/1e6:.2f}M params, vocab={self.student_brain.tokenizer.vocab_size}")

        # Build a shared tokenizer: union of teacher + student vocab
        # We'll use teacher's tokenizer (larger vocab: 2931) to encode data
        # and map tokens to student vocab dynamically
        self.tokenizer = self.teacher_brain.tokenizer

        # Expand student vocab to match teacher
        student_vocab = self.student_brain.tokenizer.vocab_size
        teacher_vocab = self.tokenizer.vocab_size
        if student_vocab < teacher_vocab:
            log.info(f"Expanding student vocab: {student_vocab} → {teacher_vocab}")
            self._expand_student_vocab(teacher_vocab)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=lr,
            weight_decay=0.01,
            betas=(0.9, 0.95),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=5000, eta_min=lr * 0.1
        )

        self.global_step = self.student_brain.global_step
        self.loss_history: list = []
        log.info(f"Trainer ready. Student at step {self.global_step}")

    def _expand_student_vocab(self, new_vocab_size: int):
        """Resize student embedding + head to match teacher vocab using built-in resize."""
        old_vocab = self.student.config.vocab_size
        if new_vocab_size <= old_vocab:
            return
        # Use the network's built-in resize (keeps tied weights, updates config)
        self.student.resize_token_embeddings(new_vocab_size)
        # Also update student brain's tokenizer reference so generate() works
        self.student_brain.tokenizer = self.tokenizer
        log.info(f"  Student vocab expanded: {old_vocab} → {new_vocab_size}")

    def _tokenize_text(self, text: str) -> list:
        return self.tokenizer.encode(text)

    def _make_batches(self, token_ids: list, shuffle: bool = True):
        """Slide a window over token_ids, return list of (input, target) tensors."""
        L = self.seq_len + 1
        windows = []
        for i in range(0, len(token_ids) - L + 1, L // 2):
            windows.append(token_ids[i:i + L])
        if not windows:
            return []
        if shuffle:
            random.shuffle(windows)
        batches = []
        for i in range(0, len(windows), self.batch_size):
            chunk = windows[i:i + self.batch_size]
            if len(chunk) < 1:
                continue
            # pad to same length
            max_l = max(len(w) for w in chunk)
            padded = [w + [0] * (max_l - len(w)) for w in chunk]
            t = torch.tensor(padded, dtype=torch.long)
            x = t[:, :-1]
            y = t[:, 1:]
            batches.append((x, y))
        return batches

    @torch.no_grad()
    def _teacher_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Get teacher soft labels (on CPU)."""
        x_cpu = x.to(self.teacher_device)
        logits, _ = self.teacher(x_cpu)  # returns (logits, loss_or_None)
        return logits.to(self.device)

    def _distill_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Combined loss:
          alpha    * CE(student, real_targets)
          (1-alpha)* KL(soft_student || soft_teacher) * T^2
        """
        B, T, V_s = student_logits.shape
        V_t = teacher_logits.shape[-1]

        # Cross-entropy on hard targets
        ce_loss = F.cross_entropy(
            student_logits.reshape(-1, V_s),
            targets.reshape(-1).to(self.device),
            ignore_index=0,
        )

        # KL distillation — only over shared vocab
        V_min = min(V_s, V_t)
        s_log_soft = F.log_softmax(student_logits[:, :, :V_min] / self.temperature, dim=-1)
        t_soft = F.softmax(teacher_logits[:, :, :V_min] / self.temperature, dim=-1)
        kl_loss = F.kl_div(
            s_log_soft.reshape(-1, V_min),
            t_soft.reshape(-1, V_min),
            reduction="batchmean",
        ) * (self.temperature ** 2)

        return self.alpha * ce_loss + (1.0 - self.alpha) * kl_loss, ce_loss.item(), kl_loss.item()

    def train_on_corpus(
        self,
        corpus_path: str,
        max_steps: int = 2000,
        save_every: int = 500,
        log_every: int = 50,
        phase_name: str = "distill",
        max_chars: int = 60_000_000,
        autosave_seconds: int = 240,
    ):
        """Main training loop over a text corpus."""
        log.info(f"=== Phase: {phase_name} | max_steps={max_steps} ===")
        text = Path(corpus_path).read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            log.info(f"Capping corpus {len(text):,} -> {max_chars:,} chars (memory guard)")
            text = text[:max_chars]
        log.info(f"Corpus: {len(text):,} chars from {corpus_path}")

        token_ids = self._tokenize_text(text)
        log.info(f"Tokenized: {len(token_ids):,} tokens, vocab_size={self.tokenizer.vocab_size}")

        batches = self._make_batches(token_ids, shuffle=True)
        log.info(f"Batches: {len(batches)} (seq_len={self.seq_len}, batch_size={self.batch_size})")

        if not batches:
            log.warning("No batches! Corpus too small for seq_len. Skipping.")
            return

        step = 0
        accum_loss = 0.0
        accum_ce = 0.0
        accum_kl = 0.0
        t0 = time.time()
        last_save_ts = time.time()
        self.optimizer.zero_grad()

        while step < max_steps:
            random.shuffle(batches)
            for i, (x, y) in enumerate(batches):
                if step >= max_steps:
                    break

                x = x.to(self.device)
                y = y.to(self.device)

                # Student forward — network returns (logits, loss_or_None)
                student_logits, _ = self.student(x)

                # Teacher soft labels
                teacher_logits = self._teacher_logits(x)

                # Combined loss
                loss, ce, kl = self._distill_loss(student_logits, teacher_logits, y)
                (loss / self.grad_accum).backward()

                accum_loss += loss.item()
                accum_ce += ce
                accum_kl += kl

                if (i + 1) % self.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    step += 1
                    self.global_step += 1

                    if step % log_every == 0:
                        avg_loss = accum_loss / log_every
                        avg_ce = accum_ce / log_every
                        avg_kl = accum_kl / log_every
                        elapsed = time.time() - t0
                        lr = self.optimizer.param_groups[0]["lr"]
                        log.info(
                            f"  step={step}/{max_steps} | loss={avg_loss:.4f} "
                            f"| CE={avg_ce:.4f} | KL={avg_kl:.4f} "
                            f"| lr={lr:.2e} | {elapsed:.0f}s"
                        )
                        self.loss_history.append({
                            "step": self.global_step,
                            "loss": avg_loss,
                            "ce": avg_ce,
                            "kl": avg_kl,
                            "phase": phase_name,
                        })
                        accum_loss = 0.0
                        accum_ce = 0.0
                        accum_kl = 0.0
                        t0 = time.time()

                    if step % save_every == 0:
                        self._save(phase_name)
                        last_save_ts = time.time()
                    elif autosave_seconds and time.time() - last_save_ts >= autosave_seconds:
                        log.info(f"  Autosave: {autosave_seconds}s since last checkpoint")
                        self._save(f"{phase_name}_autosave")
                        last_save_ts = time.time()

        # Final save
        self._save(phase_name)
        log.info(f"Phase '{phase_name}' complete at global_step={self.global_step}")

    def _save(self, tag: str = ""):
        """Save student checkpoint + update the KAIN_STATE latest pointer."""
        log.info(f"  Saving checkpoint (step={self.global_step})...")
        # Keep the brain's own step counter truthful so the file and the pointer
        # agree about where training stopped.
        try:
            self.student_brain.engine.scheduler.global_step = self.global_step
        except Exception:
            pass
        self.student.to("cpu")
        # Update the brain's internal model state
        self.student_brain._model = self.student
        self.student_brain.save_checkpoint(str(STUDENT_CKPT))
        self.student.to(self.device)
        save_latest_pointer(
            STUDENT_CKPT,
            tier="100m",
            epoch=self.global_step,
            loss=self.loss_history[-1]["loss"] if self.loss_history else 0.0,
            extra={"phase": tag, "global_step": self.global_step},
        )
        log.info(f"  Saved → {STUDENT_CKPT} (latest pointer updated)")

    def test_generation(self, prompts: Optional[list] = None):
        """Quick generation test."""
        if prompts is None:
            prompts = [
                "The capital of France is",
                "Gravity is a force that",
                "In mathematics, a prime number",
                "Hello, I am KAIN",
                "Python is a programming language",
            ]
        self.student.eval()
        self.student_brain._model = self.student
        self.student_brain.tokenizer = self.tokenizer
        log.info("\n--- Generation Test ---")
        for p in prompts:
            with torch.no_grad():
                out = self.student_brain.generate(p, max_new_tokens=40, temperature=0.7, top_k=50)
            log.info(f"  PROMPT: {p}")
            log.info(f"  OUTPUT: {out}")
            log.info("")
        self.student.train()


# ─────────────────────────── CURRICULUM PHASES ──────────────────────────────

def run_curriculum_distillation(total_steps: int = 3000, quick: bool = False):
    """
    Multi-phase CDC training:
    Phase 1: Synthetic corpus (vocabulary + basic patterns) - 1000 steps
    Phase 2: WikiText (real language) - 1500 steps
    Phase 3: QA + reasoning fine-tune - 500 steps
    """
    if quick:
        total_steps = 300
        p1, p2, p3 = 100, 150, 50
    else:
        p1 = int(total_steps * 0.30)
        p2 = int(total_steps * 0.55)
        p3 = total_steps - p1 - p2

    trainer = DistillTrainer(
        lr=3e-4,
        batch_size=4,
        grad_accum=8,
        seq_len=128,
    )

    # ── Phase 1: Synthetic corpus ────────────────────────────────────────────
    log.info(f"\n{'='*60}")
    log.info("PHASE 1: Synthetic Knowledge Corpus")
    log.info(f"{'='*60}")
    synth_path = generate_synthetic_corpus()
    trainer.train_on_corpus(str(synth_path), max_steps=p1, phase_name="synthetic_pretrain")
    trainer.test_generation()

    # ── Phase 2: Real data (WikiText-103) ────────────────────────────────────
    log.info(f"\n{'='*60}")
    log.info("PHASE 2: Real English Text (TinyStories + synthetic)")
    log.info(f"{'='*60}")
    real_path = download_real_text()
    if real_path and real_path.exists():
        trainer.train_on_corpus(str(real_path), max_steps=p2, phase_name="real_text_pretrain")
    else:
        log.warning("Real corpus download failed — using extended synthetic corpus for Phase 2")
        # Double up on synthetic
        trainer.train_on_corpus(str(synth_path), max_steps=p2, phase_name="synthetic_extended")
    trainer.test_generation()

    # ── Phase 3: QA + reasoning fine-tune ───────────────────────────────────
    log.info(f"\n{'='*60}")
    log.info("PHASE 3: QA + Reasoning Fine-tune")
    log.info(f"{'='*60}")
    # Build a focused QA corpus
    qa_corpus = DATA_DIR / "qa_finetune.txt"
    qa_text = _build_qa_corpus()
    qa_corpus.write_text(qa_text, encoding="utf-8")
    trainer.train_on_corpus(str(qa_corpus), max_steps=p3, phase_name="qa_finetune")
    trainer.test_generation()

    log.info("\n" + "="*60)
    log.info("CDC TRAINING COMPLETE")
    log.info(f"  Student global_step: {trainer.global_step}")
    log.info(f"  Checkpoint: {STUDENT_CKPT}")
    if trainer.loss_history:
        last = trainer.loss_history[-1]
        log.info(f"  Final loss: {last['loss']:.4f} (CE={last['ce']:.4f}, KL={last['kl']:.4f})")
    log.info("="*60)
    return trainer


def _build_qa_corpus() -> str:
    """Build a focused QA + instruction corpus for phase 3."""
    pairs = [
        ("What is the capital of France?", "The capital of France is Paris. Paris is a beautiful city known as the City of Light."),
        ("What is the capital of Germany?", "The capital of Germany is Berlin. Berlin is the largest city in Germany."),
        ("What is the capital of Italy?", "The capital of Italy is Rome. Rome is known as the Eternal City."),
        ("What is the capital of Spain?", "The capital of Spain is Madrid. Madrid is the largest city in Spain."),
        ("What is the capital of Japan?", "The capital of Japan is Tokyo. Tokyo is one of the most populous cities in the world."),
        ("What is the capital of China?", "The capital of China is Beijing. Beijing has been the capital for many centuries."),
        ("What is the capital of India?", "The capital of India is New Delhi. New Delhi is located in northern India."),
        ("What is the capital of Brazil?", "The capital of Brazil is Brasília. Brasília was purpose-built as the capital."),
        ("What is the capital of Australia?", "The capital of Australia is Canberra. Canberra was chosen as a compromise between Sydney and Melbourne."),
        ("What is the capital of Canada?", "The capital of Canada is Ottawa. Ottawa is located in the province of Ontario."),
        ("What is 5 plus 3?", "5 plus 3 equals 8. Addition combines two numbers together."),
        ("What is 10 minus 4?", "10 minus 4 equals 6. Subtraction removes one number from another."),
        ("What is 6 times 7?", "6 times 7 equals 42. Multiplication is repeated addition."),
        ("What is 20 divided by 5?", "20 divided by 5 equals 4. Division splits a number into equal parts."),
        ("What is the square root of 16?", "The square root of 16 is 4, because 4 times 4 equals 16."),
        ("What is pi?", "Pi is approximately 3.14159. It is the ratio of a circle's circumference to its diameter."),
        ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare. It is one of the most famous plays ever written."),
        ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci. It is considered one of the greatest paintings in history."),
        ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth. It covers more than 165 million square kilometers."),
        ("What is the longest river?", "The Nile River in Africa is traditionally considered the longest river in the world at approximately 6,650 kilometers."),
        ("How many continents are there?", "There are 7 continents on Earth: Africa, Antarctica, Asia, Australia, Europe, North America, and South America."),
        ("How many planets are in the solar system?", "There are 8 planets in our solar system: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."),
        ("What is the smallest planet?", "Mercury is the smallest planet in the solar system. It is also the closest planet to the Sun."),
        ("What is the largest planet?", "Jupiter is the largest planet in the solar system. It is so large that all other planets could fit inside it."),
        ("What is water made of?", "Water is made of two hydrogen atoms and one oxygen atom, giving it the chemical formula H2O."),
        ("What is an ecosystem?", "An ecosystem is a community of living organisms interacting with each other and their physical environment."),
        ("What causes seasons?", "Seasons are caused by the tilt of Earth's axis as it orbits the Sun. When a hemisphere tilts toward the Sun, it experiences summer."),
        ("What is inflation?", "Inflation is the rate at which the general level of prices for goods and services rises over time, reducing purchasing power."),
        ("What is democracy?", "Democracy is a system of government in which citizens vote to elect their leaders and make decisions about how they are governed."),
        ("What is an algorithm?", "An algorithm is a step-by-step set of instructions for solving a problem or completing a task. Algorithms are fundamental to computer programming."),
    ]

    # Procedural basic-activity curriculum: arithmetic + world capitals.
    rng = random.Random(7)
    generated = []
    # Single-digit arithmetic: every combination, so the mapping is learnable.
    for a in range(10):
        for b in range(10):
            generated.append((f"What is {a} plus {b}?", f"{a} plus {b} equals {a + b}."))
    for hi in range(10):
        for lo in range(10):
            a, b = max(hi, lo), min(hi, lo)
            generated.append((f"What is {a} minus {b}?", f"{a} minus {b} equals {a - b}."))
    for a in range(10):
        for b in range(10):
            generated.append((f"What is {a} times {b}?", f"{a} times {b} equals {a * b}."))
    for b in range(1, 10):
        for ans in range(10):
            a = b * ans
            generated.append((f"What is {a} divided by {b}?", f"{a} divided by {b} equals {ans}."))
    # A slice of two-digit problems for scale.
    for _ in range(300):
        word = rng.choice(["plus", "minus", "times", "divided by"])
        if word == "plus":
            a, b = rng.randint(10, 50), rng.randint(10, 50)
            ans = a + b
        elif word == "minus":
            a, b = sorted((rng.randint(10, 50), rng.randint(10, 50)), reverse=True)
            ans = a - b
        elif word == "times":
            a, b = rng.randint(2, 12), rng.randint(2, 12)
            ans = a * b
        else:
            b, ans = rng.randint(2, 12), rng.randint(2, 12)
            a = b * ans
        generated.append((f"What is {a} {word} {b}?", f"{a} {word} {b} equals {ans}."))

    capitals = {
        "France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Germany": "Berlin",
        "Spain": "Madrid", "China": "Beijing", "India": "New Delhi",
        "Brazil": "Brasilia", "Australia": "Canberra", "Canada": "Ottawa",
        "Egypt": "Cairo", "Greece": "Athens", "Russia": "Moscow",
        "Mexico": "Mexico City", "Kenya": "Nairobi", "Norway": "Oslo",
        "Sweden": "Stockholm", "Finland": "Helsinki", "Poland": "Warsaw",
        "Austria": "Vienna",
    }
    for country, capital in capitals.items():
        generated.append((f"What is the capital of {country}?", f"The capital of {country} is {capital}."))

    lines = []
    for q, a in generated * 3:
        lines.append(f"Question: {q}\nAnswer: {a}\n\n")
    for q, a in pairs * 10:
        lines.append(f"Question: {q}\nAnswer: {a}\n\n")

    # Also add instruction format
    for q, a in pairs * 3:
        lines.append(f"User: {q}\nKAIN: {a}\n\n")

    random.shuffle(lines)
    return "\n".join(lines)


# ─────────────────────────────── MAIN ────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="KAIN Curriculum Distillation Chain Trainer")
    parser.add_argument("--phase", choices=["all", "synthetic", "wiki", "qa", "test"], default="all")
    parser.add_argument("--steps", type=int, default=2000, help="Total training steps")
    parser.add_argument("--quick", action="store_true", help="Quick mode (300 steps for testing)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.6, help="CE loss weight (1-alpha = KL weight)")
    args = parser.parse_args()

    if args.phase == "test":
        log.info("Test mode: loading student and running generation test")
        trainer = DistillTrainer(lr=args.lr, batch_size=args.batch, seq_len=args.seq_len, alpha=args.alpha)
        trainer.test_generation()
        return

    if args.phase == "all":
        run_curriculum_distillation(total_steps=args.steps, quick=args.quick)
        return

    # Single phase
    trainer = DistillTrainer(lr=args.lr, batch_size=args.batch, seq_len=args.seq_len, alpha=args.alpha)

    if args.phase == "synthetic":
        synth_path = generate_synthetic_corpus()
        trainer.train_on_corpus(str(synth_path), max_steps=args.steps, phase_name="synthetic_pretrain")
        trainer.test_generation()

    elif args.phase == "wiki":
        real_path = download_real_text()
        if real_path:
            trainer.train_on_corpus(str(real_path), max_steps=args.steps, phase_name="real_text_pretrain")
        else:
            log.error("Real corpus download failed.")
        trainer.test_generation()

    elif args.phase == "qa":
        qa_corpus = DATA_DIR / "qa_finetune.txt"
        qa_corpus.write_text(_build_qa_corpus(), encoding="utf-8")
        trainer.train_on_corpus(str(qa_corpus), max_steps=args.steps, phase_name="qa_finetune")
        trainer.test_generation()


if __name__ == "__main__":
    main()
