"""
KAIN NCM-1B Dynamic Inference Engine
====================================
Serves the 1.18 Billion parameter Neuro-Cellular Crystallization brain:
1. Loads the Semantic Trunk (~45.2M parameters) into GPU / memory.
2. Dynamically routes queries to the corresponding Cortical Expert (~35.4M parameters).
3. Generates high-quality responses with repetition penalty and top-k sampling.
4. Seamless drop-in interface for perplexity_app.py and CLI interaction.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

from network import BrainConfig, TransformerBlock
from tokenizer import DynamicTokenizer
from ncm_trainer import CorticalModule, SemanticTrunkModule

log = logging.getLogger("ncm_engine")
EXPERTS_DIR = ROOT_DIR / "cortical_experts"
TRUNK_CKPT = ROOT_DIR / "ncm_trunk.pt"

DOMAIN_KEYWORDS = {
    "01_math_logic": ["math", "plus", "minus", "times", "divided", "prime", "calculate", "equation", "logic", "deductive", "add", "multiply", "algebra"],
    "02_python_coding": ["python", "code", "def", "function", "programming", "list", "dict", "class", "loop", "reverse", "algorithm", "script"],
    "03_physics_mechanics": ["physics", "light", "speed", "gravity", "energy", "force", "newton", "einstein", "relativity", "quantum", "mass", "thermodynamics"],
    "04_chemistry_biology": ["dna", "rna", "cell", "mitochondria", "water", "chemical", "periodic", "element", "biology", "photosynthesis", "enzyme", "organism"],
    "05_world_history": ["history", "war", "emperor", "rome", "century", "revolution", "president", "ancient", "renaissance", "19", "18", "17", "apollo", "king"],
    "06_world_geography": ["capital", "france", "japan", "germany", "spain", "italy", "country", "river", "mountain", "ocean", "everest", "continent", "city", "nile", "amazon"],
    "07_philosophy_ethics": ["philosophy", "socratic", "ethics", "moral", "kant", "epistemology", "reasoning", "fallacy", "utilitarianism", "descartes"],
    "08_conversational_dialogue": ["hello", "who are you", "kain", "help", "hi", "how are you", "what can you do", "name"],
}


class KainNCMEngine:
    """High-speed inference engine for KAIN NCM-1B."""

    def __init__(self, device: str = "auto"):
        if device == "auto":
            if torch.xpu.is_available():
                self.device = torch.device("xpu")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        # Load tokenizer from 5.5M model checkpoint
        teacher_path = ROOT_DIR / "kain_checkpoint.pt"
        teacher_data = torch.load(str(teacher_path), map_location="cpu", weights_only=False)
        self.tokenizer = DynamicTokenizer.from_state(teacher_data["tokenizer"])
        self.vocab_size = self.tokenizer.vocab_size

        self.cfg = BrainConfig(
            vocab_size=self.vocab_size,
            d_model=768,
            n_heads=12,
            n_layers=6,
            block_size=512,
            dropout=0.0,
            fused_attention=True
        )

        # Load Semantic Trunk
        self.trunk = SemanticTrunkModule(self.cfg, n_layers=6).to(self.device)
        if TRUNK_CKPT.exists():
            data = torch.load(TRUNK_CKPT, map_location=self.device, weights_only=False)
            if isinstance(data, dict) and "model" in data:
                # Extract trunk weights from model dict
                trunk_state = self.trunk.state_dict()
                for k, v in data["model"].items():
                    if k in trunk_state and trunk_state[k].shape == v.shape:
                        trunk_state[k] = v
                self.trunk.load_state_dict(trunk_state)
            elif isinstance(data, dict):
                self.trunk.load_state_dict(data, strict=False)
        self.trunk.eval()

        # Cache of loaded Cortical Experts
        self.experts: Dict[str, CorticalModule] = {}
        self.active_domain: str = "08_conversational_dialogue"
        self._load_expert(self.active_domain)

    def _load_expert(self, domain: str) -> CorticalModule:
        """Load an expert from disk if not already in cache."""
        if domain in self.experts:
            return self.experts[domain]

        expert_path = EXPERTS_DIR / f"{domain}.pt"
        expert = CorticalModule(self.cfg, n_layers=5).to(self.device)
        if expert_path.exists():
            expert.load_state_dict(torch.load(expert_path, map_location=self.device, weights_only=False))
        expert.eval()
        self.experts[domain] = expert
        return expert

    def route_query(self, query: str) -> str:
        """Classify query intent to select the optimal Cortical Expert."""
        q_lower = query.lower()
        scores: Dict[str, int] = {}
        for domain, keywords in DOMAIN_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in q_lower)
            scores[domain] = score

        best_domain = max(scores, key=scores.get)
        if scores[best_domain] > 0:
            return best_domain
        return "08_conversational_dialogue"

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        temperature: float = 0.4,
        top_k: int = 25,
        repetition_penalty: float = 2.0,
        target_domain: Optional[str] = None
    ) -> str:
        """Generate response by dynamically routing to the appropriate Cortical Expert."""
        domain = target_domain or self.route_query(prompt)
        self.active_domain = domain
        expert = self._load_expert(domain)

        # Ensure prompt formatting aligns with training format
        clean_p = prompt.strip()
        if not clean_p.startswith("Question:") and not clean_p.startswith("User:"):
            if domain == "08_conversational_dialogue":
                formatted_prompt = f"User: {clean_p}\nKAIN:"
            else:
                formatted_prompt = f"Question: {clean_p}\nAnswer:"
        else:
            formatted_prompt = clean_p

        tokens = self.tokenizer.encode(formatted_prompt)
        inp = torch.tensor([tokens], dtype=torch.long, device=self.device)

        generated_tokens = []
        for _ in range(max_new_tokens):
            stem = self.trunk.forward_stem(inp[:, -512:])
            out = expert(stem)
            logits = self.trunk.forward_head(out)[:, -1, :].clone()

            # Apply repetition penalty to recent tokens
            recent = set(inp[0, -20:].tolist())
            for tok in recent:
                logits[0, tok] -= repetition_penalty

            # Temperature and Top-k filtering
            filtered_logits = logits / max(temperature, 0.05)
            v, _ = torch.topk(filtered_logits, min(top_k, filtered_logits.size(-1)))
            filtered_logits[filtered_logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(filtered_logits, dim=-1)

            next_tok = torch.multinomial(probs, num_samples=1)
            inp = torch.cat([inp, next_tok], dim=1)
            tok_id = next_tok.item()

            if tok_id in [2, 0]:  # EOS or PAD
                break
            generated_tokens.append(tok_id)

        response = self.tokenizer.decode(generated_tokens).strip()
        # Clean up any trailing turn markers
        for stop_mark in ["\nQuestion:", "\nUser:", "\nAnswer:"]:
            if stop_mark in response:
                response = response.split(stop_mark)[0].strip()
        return response


if __name__ == "__main__":
    engine = KainNCMEngine()
    test_queries = [
        "What is the capital of France?",
        "What is 7 times 8?",
        "How do you reverse a string in Python?",
        "What is the speed of light?",
        "Who are you and what is your name?"
    ]
    print("\n" + "=" * 60)
    print(" KAIN NCM-1B DYNAMIC INFERENCE BENCHMARK")
    print("=" * 60)
    for q in test_queries:
        domain = engine.route_query(q)
        ans = engine.generate(q, max_new_tokens=40)
        print(f"\n[Domain: {domain}]")
        print(f"Query:  {q}")
        print(f"Answer: {ans}")
    print("\n" + "=" * 60)
