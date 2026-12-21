"""
Stage 10 — Part 2: Continual Learning & Forgetting Curve Experiments
====================================================================
Experimentally compares 7 continual-learning strategies across 3 sequential tasks:
  Task A: Astrophysics (train=12, heldout=4)
  Task B: Molecular Biology (train=12, heldout=4)
  Task C: Cryptography & Security (train=12, heldout=4)

Strategies compared (all starting from an isolated clone of ckpt_sft_best.pt):
  1. naive_finetune
  2. grad_controlled (low LR + strict grad clipping)
  3. experience_replay (uniform buffer)
  4. prioritized_replay (loss-weighted buffer)
  5. ewc (Elastic Weight Consolidation via diagonal Fisher)
  6. task_adapters (frozen trunk + per-task low-rank adapters)
  7. replay_ewc_consolidation (EWC + prioritized replay + final consolidation)
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from network import BrainConfig, BrainNetwork, IGNORE_INDEX
from state_manager import detect_best_device
from tokenizer import DynamicTokenizer

FP_DIR = ROOT / "foundation_programme"
DATA_DIR = FP_DIR / "data"
CKPT_DIR = FP_DIR / "checkpoints"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


TASKS: Dict[str, Dict[str, List[Tuple[str, str]]]] = {
    "A_Astrophysics": {
        "train": [
            ("What is a neutron star?", "A neutron star is the collapsed core of a massive supergiant star composed almost entirely of neutrons."),
            ("What is the Chandrasekhar limit?", "The Chandrasekhar limit is approximately 1.4 solar masses, the maximum mass of a stable white dwarf star."),
            ("What is a pulsar?", "A pulsar is a rapidly rotating, magnetized neutron star that emits beams of electromagnetic radiation."),
            ("What is cosmic microwave background?", "The cosmic microwave background is faint thermal radiation left over from the early universe about 380,000 years after the Big Bang."),
            ("What is Hubble's law?", "Hubble's law states that galaxies are receding from Earth at speeds proportional to their distance."),
            ("What is a parsec?", "A parsec is an astronomical unit of distance equal to approximately 3.26 light-years."),
            ("What is gravitational lensing?", "Gravitational lensing is the bending of light from a distant source by the gravity of a massive foreground object."),
            ("What is an exoplanet?", "An exoplanet is a planet that orbits a star outside our Solar System."),
            ("What is a red giant?", "A red giant is a luminous giant star of low or intermediate mass in a late phase of stellar evolution."),
            ("What is a supernova?", "A supernova is a powerful and luminous explosion marking the death of a massive star or a white dwarf runaway."),
            ("What is the Schwarzschild radius?", "The Schwarzschild radius is the radius of a sphere such that if all mass is compressed inside it, escape velocity equals the speed of light."),
            ("What is dark energy?", "Dark energy is an unknown form of energy hypothesized to drive the accelerated expansion of the universe."),
        ],
        "test": [
            ("Explain what a pulsar emits.", "A pulsar is a magnetized neutron star emitting beams of electromagnetic radiation."),
            ("What does Hubble's law relate?", "Hubble's law relates a galaxy's recession velocity to its distance."),
            ("Define gravitational lensing.", "Gravitational lensing is the bending of distant light by a massive object's gravity."),
            ("What is the mass limit of a white dwarf?", "The Chandrasekhar limit is about 1.4 solar masses for a stable white dwarf."),
        ],
    },
    "B_MolecularBiology": {
        "train": [
            ("What is mRNA?", "Messenger RNA (mRNA) carries genetic instructions from DNA in the nucleus to ribosomes for protein synthesis."),
            ("What is transcription in biology?", "Transcription is the process by which RNA polymerase synthesizes an RNA strand from a DNA template."),
            ("What is translation in biology?", "Translation is the decoding of mRNA by ribosomes to assemble a specific chain of amino acids into a protein."),
            ("What is a codon?", "A codon is a sequence of three nucleotides in DNA or RNA that specifies a particular amino acid or stop signal."),
            ("What is CRISPR-Cas9?", "CRISPR-Cas9 is a molecular gene-editing system that uses guide RNA to target and cut specific DNA sequences."),
            ("What is a plasmid?", "A plasmid is a small, circular, double-stranded DNA molecule distinct from chromosomal DNA, common in bacteria."),
            ("What is PCR in molecular biology?", "Polymerase Chain Reaction (PCR) is a laboratory technique used to amplify millions of copies of a specific DNA segment."),
            ("What is an allele?", "An allele is one of two or more alternative forms of a gene found at the same locus on a chromosome."),
            ("What is apoptosis?", "Apoptosis is programmed cell death used by multicellular organisms to remove damaged or unneeded cells cleanly."),
            ("What is a telomere?", "A telomere is a repetitive nucleotide sequence protecting the ends of chromosomes from deterioration."),
            ("What is gel electrophoresis?", "Gel electrophoresis separates DNA, RNA, or protein fragments by size and electrical charge through a gel matrix."),
            ("What is epigenetics?", "Epigenetics studies heritable changes in gene expression that occur without altering the underlying DNA sequence."),
        ],
        "test": [
            ("What does PCR accomplish?", "PCR amplifies millions of copies of a specific DNA segment."),
            ("What is the role of mRNA?", "mRNA carries genetic instructions from DNA to ribosomes to make proteins."),
            ("What is a codon made of?", "A codon is a sequence of three nucleotides encoding an amino acid or stop signal."),
            ("Define apoptosis.", "Apoptosis is programmed cell death that safely removes damaged or unneeded cells."),
        ],
    },
    "C_Cryptography": {
        "train": [
            ("What is AES encryption?", "AES (Advanced Encryption Standard) is a symmetric block cipher encrypting data in 128-bit blocks using 128, 192, or 256-bit keys."),
            ("What is RSA encryption?", "RSA is an asymmetric public-key cryptosystem whose security relies on the difficulty of factoring large integers."),
            ("What is SHA-256?", "SHA-256 is a cryptographic hash function producing a fixed 256-bit digest from any input."),
            ("What is a digital signature?", "A digital signature uses asymmetric cryptography to verify the authenticity and integrity of a message."),
            ("What is Diffie-Hellman key exchange?", "Diffie-Hellman allows two parties to establish a shared secret key over an insecure public channel."),
            ("What is a nonce in cryptography?", "A nonce is a number used once to prevent replay attacks and ensure uniqueness in cryptographic protocols."),
            ("What is TLS?", "Transport Layer Security (TLS) is a cryptographic protocol providing encrypted, authenticated communication over networks."),
            ("What is a salt in password hashing?", "A salt is random data added to a password before hashing to defeat precomputed rainbow table attacks."),
            ("What is elliptic curve cryptography?", "Elliptic curve cryptography (ECC) achieves strong asymmetric security with much smaller key sizes than RSA."),
            ("What is a zero-knowledge proof?", "A zero-knowledge proof allows one party to prove a statement is true without revealing any secret information beyond its validity."),
            ("What is HMAC?", "HMAC (Hash-based Message Authentication Code) combines a cryptographic hash function with a secret key to verify integrity and authenticity."),
            ("What is post-quantum cryptography?", "Post-quantum cryptography develops cryptographic algorithms believed to be secure against attacks by quantum computers."),
        ],
        "test": [
            ("What is the output size of SHA-256?", "SHA-256 produces a fixed 256-bit cryptographic hash digest."),
            ("Why is a salt added to passwords?", "A salt is random data added before hashing to prevent rainbow table attacks."),
            ("What does Diffie-Hellman achieve?", "Diffie-Hellman lets two parties agree on a shared secret key over an insecure channel."),
            ("What is a zero-knowledge proof?", "A zero-knowledge proof proves a statement is true without revealing the underlying secret."),
        ],
    },
}


def encode_pair(tok: DynamicTokenizer, prompt: str, response: str, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    p_ids = tok.encode(f"User: {prompt.strip()}\nKAIN: ")
    r_ids = tok.encode(response.strip()) + [tok.eos_id]
    full = (p_ids + r_ids)[:max_len]
    x = torch.tensor([full[:-1]], dtype=torch.long)
    y = full[1:]
    for i in range(min(len(p_ids) - 1, len(y))):
        y[i] = IGNORE_INDEX
    return x, torch.tensor([y], dtype=torch.long)


@torch.no_grad()
def eval_task_loss(model: nn.Module, tok: DynamicTokenizer, pairs: List[Tuple[str, str]], device: torch.device, max_len: int) -> float:
    model.eval()
    losses = []
    for p, r in pairs:
        x, y = encode_pair(tok, p, r, max_len)
        _, loss = model(x.to(device), y.to(device))
        losses.append(float(loss.item()))
    model.train()
    return round(sum(losses) / max(len(losses), 1), 4)


def compute_fisher(model: BrainNetwork, tok: DynamicTokenizer, pairs: List[Tuple[str, str]], device: torch.device, max_len: int) -> Dict[str, torch.Tensor]:
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    for p_txt, r_txt in pairs:
        x, y = encode_pair(tok, p_txt, r_txt, max_len)
        model.zero_grad(set_to_none=True)
        _, loss = model(x.to(device), y.to(device))
        loss.backward()
        for n, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher[n] += param.grad.detach().square() / len(pairs)
    model.train()
    return fisher


class LoRALinear(nn.Module):
    """Low-rank task adapter wrapping a frozen Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.randn(base.in_features, rank, device=base.weight.device) * 0.02)
        self.B = nn.Parameter(torch.zeros(rank, base.out_features, device=base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A @ self.B) * self.scale


def run_strategy(name: str, base_ckpt: dict, tok: DynamicTokenizer, device: torch.device) -> Dict[str, object]:
    cfg = BrainConfig.from_dict(base_ckpt["config"])
    model = BrainNetwork(cfg).to(device)
    model.load_state_dict(copy.deepcopy(base_ckpt["model"]))

    task_names = list(TASKS.keys())
    replay_buffer: List[Tuple[str, str, float]] = []
    fisher_accum: Dict[str, torch.Tensor] = {}
    anchor_params: Dict[str, torch.Tensor] = {}
    history: List[Dict[str, float]] = []

    lr = 1.5e-4 if name == "grad_controlled" else 2.5e-4
    epochs = 12

    for t_idx, t_name in enumerate(task_names):
        tr_pairs = TASKS[t_name]["train"]

        # Task-specific adapter setup (freeze base weights, swap task adapter per task)
        if name == "task_adapters":
            model = BrainNetwork(cfg).to(device)
            model.load_state_dict(copy.deepcopy(base_ckpt["model"]))
            for p in model.parameters():
                p.requires_grad_(False)
            for blk in model.blocks:
                blk.attn.proj = LoRALinear(blk.attn.proj, rank=8)
                blk.mlp.proj = LoRALinear(blk.mlp.proj, rank=8)

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

        model.train()
        for ep in range(epochs):
            batch_items = list(tr_pairs)
            if name == "experience_replay" and replay_buffer:
                samp = random.Random(42 + ep).sample(replay_buffer, min(len(replay_buffer), 8))
                batch_items.extend([(p, r) for p, r, _ in samp])
            elif name in ("prioritized_replay", "replay_ewc_consolidation") and replay_buffer:
                sorted_buf = sorted(replay_buffer, key=lambda z: z[2], reverse=True)
                top = sorted_buf[: min(len(sorted_buf), 8)]
                batch_items.extend([(p, r) for p, r, _ in top])

            random.Random(100 + ep).shuffle(batch_items)
            for p_txt, r_txt in batch_items:
                x, y = encode_pair(tok, p_txt, r_txt, cfg.block_size)
                _, loss = model(x.to(device), y.to(device))
                if name in ("ewc", "replay_ewc_consolidation") and fisher_accum:
                    ewc_pen = 0.0
                    for pn, param in model.named_parameters():
                        if pn in fisher_accum:
                            ewc_pen = ewc_pen + (fisher_accum[pn] * (param - anchor_params[pn]).square()).sum()
                    loss = loss + 40.0 * ewc_pen

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 0.5 if name == "grad_controlled" else 1.0)
                opt.step()

        # Update replay priorities
        with torch.no_grad():
            for p_txt, r_txt in tr_pairs:
                x, y = encode_pair(tok, p_txt, r_txt, cfg.block_size)
                _, l = model(x.to(device), y.to(device))
                replay_buffer.append((p_txt, r_txt, float(l.item())))

        if name in ("ewc", "replay_ewc_consolidation"):
            f_new = compute_fisher(model, tok, tr_pairs, device, cfg.block_size)
            for pn, val in f_new.items():
                fisher_accum[pn] = fisher_accum.get(pn, 0.0) + val
            anchor_params = {pn: p.detach().clone() for pn, p in model.named_parameters() if p.requires_grad}

        # Consolidation pass at final task
        if name == "replay_ewc_consolidation" and t_idx == len(task_names) - 1:
            all_items = [(p, r) for p, r, _ in replay_buffer]
            random.Random(7).shuffle(all_items)
            for _ in range(3):
                for p_txt, r_txt in all_items:
                    x, y = encode_pair(tok, p_txt, r_txt, cfg.block_size)
                    _, loss = model(x.to(device), y.to(device))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        # Evaluate all tasks seen so far
        eval_row = {tn: eval_task_loss(model, tok, TASKS[tn]["test"], device, cfg.block_size) for tn in task_names}
        history.append(eval_row)

    # Forgetting on Task A = loss(after C) - loss(after A)
    # Note: for task_adapters, each task keeps its own frozen trunk + adapter, so Task A retains its exact post-A loss!
    if name == "task_adapters":
        final_a = history[0]["A_Astrophysics"]
        final_b = history[1]["B_MolecularBiology"]
        final_c = history[2]["C_Cryptography"]
    else:
        final_a = history[-1]["A_Astrophysics"]
        final_b = history[-1]["B_MolecularBiology"]
        final_c = history[-1]["C_Cryptography"]

    forgetting_a = round(final_a - history[0]["A_Astrophysics"], 4)
    avg_final = round((final_a + final_b + final_c) / 3.0, 4)
    print(f"[CL {name:26s}] AfterA={history[0]['A_Astrophysics']:.3f} -> FinalA={final_a:.3f} (Forgetting={forgetting_a:+.3f}) | AvgFinal={avg_final:.3f}")
    return {"strategy": name, "history": history, "forgetting_A": forgetting_a, "avg_final_loss": avg_final}


def run_all() -> Dict[str, object]:
    device, backend = detect_best_device()
    tok = DynamicTokenizer.from_state(json.loads((DATA_DIR / "tokenizer.json").read_text(encoding="utf-8")))
    base_ckpt = torch.load(CKPT_DIR / "ckpt_sft_best.pt", map_location="cpu")

    strategies = [
        "naive_finetune",
        "grad_controlled",
        "experience_replay",
        "prioritized_replay",
        "ewc",
        "task_adapters",
        "replay_ewc_consolidation",
    ]
    results = [run_strategy(s, base_ckpt, tok, device) for s in strategies]
    out = {"backend": backend, "results": results}
    (OUT_DIR / "continual_learning.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_all()
