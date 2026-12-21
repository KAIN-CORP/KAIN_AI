"""
Stage 3: Foundation Model Data Engineering Pipeline
=================================================
Ingests real local corpora across:
- Language & Narrative (tinystories_valid.txt, starter_books)
- Science, Math, History, Geography, Reasoning (synthetic_corpus.txt, domains, universe)
- Programming & Technical Docs (repo .py / .md files, excluding venv)
- Structured & QA Knowledge (kain_master_corpus.json, qa_finetune.txt)

Applies:
1. SHA-256 document deduplication
2. Quality filtering (length, printable ratio, non-empty)
3. DynamicTokenizer BPE training (vocab_size up to 8192)
4. 95% train / 5% held-out validation split + packed token tensors
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenizer import DynamicTokenizer

FP_DIR = Path(__file__).resolve().parent
DATA_OUT = FP_DIR / "data"
DATA_OUT.mkdir(parents=True, exist_ok=True)


def is_high_quality(text: str) -> bool:
    t = text.strip()
    if len(t) < 40:
        return False
    printable = sum(1 for c in t if c.isprintable() or c in "\n\r\t")
    if printable / max(len(t), 1) < 0.95:
        return False
    return True


def collect_documents() -> List[Tuple[str, str]]:
    """Collect (domain, text) documents from verified local sources."""
    docs: List[Tuple[str, str]] = []

    # 1. Language & Narrative (cap tinystories at ~8 MB for balanced domain mix)
    ts_path = ROOT / "data" / "tinystories_valid.txt"
    if ts_path.exists():
        raw = ts_path.read_text(encoding="utf-8", errors="replace")[:8_000_000]
        for chunk in raw.split("<|endoftext|>"):
            c = chunk.strip()
            if is_high_quality(c):
                docs.append(("language", c))

    # 2. Starter books & validation prose
    for folder in (ROOT / "starter_books",):
        if folder.exists():
            for p in sorted(folder.glob("*.txt")):
                txt = p.read_text(encoding="utf-8", errors="replace")
                if is_high_quality(txt):
                    docs.append(("language", txt))

    # 3. Science, Math, General Knowledge (synthetic_corpus, domains, universe)
    syn = ROOT / "data" / "synthetic_corpus.txt"
    if syn.exists():
        raw = syn.read_text(encoding="utf-8", errors="replace")
        for block in raw.split("\n\n"):
            if is_high_quality(block):
                docs.append(("knowledge", block.strip()))

    for sub in (ROOT / "data" / "domains", ROOT / "data" / "universe"):
        if sub.exists():
            for p in sorted(sub.rglob("*.txt")) + sorted(sub.rglob("*.jsonl")):
                txt = p.read_text(encoding="utf-8", errors="replace")
                for i in range(0, len(txt), 2000):
                    piece = txt[i:i + 2000].strip()
                    if is_high_quality(piece):
                        docs.append(("science_math", piece))

    # 4. Programming & Technical Documentation (repo .py and .md, excluding venv)
    for p in sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        for i in range(0, len(txt), 2500):
            piece = txt[i:i + 2500].strip()
            if is_high_quality(piece):
                docs.append(("programming", piece))

    # 5. Structured & QA
    master_json = ROOT / "data" / "kain_master_corpus.json"
    if master_json.exists():
        items = json.loads(master_json.read_text(encoding="utf-8"))
        for it in items:
            txt = f"Question: {it['prompt']}\nAnswer: {it['response']}"
            if is_high_quality(txt):
                docs.append(("structured_qa", txt))

    return docs


def deduplicate(docs: List[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], int]:
    seen = set()
    unique: List[Tuple[str, str]] = []
    dups = 0
    for domain, text in docs:
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen:
            dups += 1
            continue
        seen.add(h)
        unique.append((domain, text))
    return unique, dups


def build_pipeline(max_vocab_size: int = 8192, seed: int = 42) -> Dict[str, object]:
    t0 = time.time()
    raw_docs = collect_documents()
    docs, dups = deduplicate(raw_docs)

    rng = random.Random(seed)
    rng.shuffle(docs)

    # Train DynamicTokenizer on a balanced sample of all domains
    tok = DynamicTokenizer(max_vocab_size=max_vocab_size, min_pair_freq=3, max_merges_per_expand=256)
    sample_texts = [t for _, t in docs[:2500]]
    joined = "\n\n".join(sample_texts)[:1_500_000]
    # Expand in rounds until target vocab or no more merges
    for _ in range(32):
        prev = tok.vocab_size
        tok.expand_vocab(joined)
        if tok.vocab_size == prev or tok.vocab_size >= max_vocab_size:
            break

    # Split 95% train / 5% validation
    split_idx = max(1, int(len(docs) * 0.95))
    train_docs = docs[:split_idx]
    val_docs = docs[split_idx:]

    def encode_pack(items: List[Tuple[str, str]]) -> torch.Tensor:
        ids: List[int] = []
        for _, txt in items:
            ids.append(tok.bos_id)
            ids.extend(tok.encode(txt))
            ids.append(tok.eos_id)
        return torch.tensor(ids, dtype=torch.long)

    train_tokens = encode_pack(train_docs)
    val_tokens = encode_pack(val_docs)

    torch.save(train_tokens, DATA_OUT / "train_tokens.pt")
    torch.save(val_tokens, DATA_OUT / "val_tokens.pt")
    (DATA_OUT / "tokenizer.json").write_text(json.dumps(tok.to_state()), encoding="utf-8")

    domain_counts: Dict[str, int] = {}
    for d, _ in docs:
        domain_counts[d] = domain_counts.get(d, 0) + 1

    stats = {
        "raw_docs": len(raw_docs),
        "unique_docs": len(docs),
        "duplicates_removed": dups,
        "vocab_size": tok.vocab_size,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_tokens": int(train_tokens.numel()),
        "val_tokens": int(val_tokens.numel()),
        "domain_counts": domain_counts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (DATA_OUT / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    build_pipeline()
