"""
KAIN AI — Top-Notch Chat Assistant Layer
========================================
Adds multi-turn conversation memory, safe exact math/percentage solving,
local knowledge-base retrieval (over KAIN's trained corpus + long-term memory),
and a toggle between:
  - Smart Chat (Neural 101.9M + Memory + Math)
  - Pure Neural Weights Only (raw BrainNetwork output)
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
CORPUS_PATH = ROOT / "data" / "kain_universal_qa_corpus.json"
RETEACH_PATH = ROOT / "data" / "kain_reteach_qa_corpus.json"

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "from", "as",
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "do", "does", "did", "can", "could", "would", "should", "will",
    "you", "your", "me", "my", "i", "we", "it", "its", "this", "that",
    "tell", "explain", "give", "please", "about", "many", "much",
}


def _tokenize_kw(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = set()
    for w in words:
        if w in _STOPWORDS or (len(w) < 2 and not w.isdigit()):
            continue
        # Light stemming so "inventing" matches "invented", "hours" matches "hour", etc.
        if len(w) > 4 and not w.isdigit():
            for suf in ("ingly", "edly", "ing", "ied", "ies", "ed", "es", "ly"):
                if w.endswith(suf) and len(w) - len(suf) >= 3:
                    w = w[: -len(suf)]
                    break
            else:
                if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
                    w = w[:-1]
        out.add(w)
    return out


# ────────────────────── SAFE ARITHMETIC & MATH SOLVER ────────────────────────

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    raise ValueError("Unsupported expression")


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return f"{int(round(val)):,}" if abs(val) >= 10000 else str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def try_solve_math(prompt: str) -> Optional[str]:
    low = prompt.strip().lower().rstrip("?.!")

    # Percentage: "what is 15% of 400" or "25 percent of 80"
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", low)
    if m_pct:
        pct = float(m_pct.group(1))
        base = float(m_pct.group(2))
        ans = (pct / 100.0) * base
        return f"{_fmt_num(pct)}% of {_fmt_num(base)} is {_fmt_num(ans)}."

    # Square root: "square root of 144" or "sqrt(144)"
    m_sqrt = re.search(r"(?:square root of|sqrt\s*\(?)\s*(\d+(?:\.\d+)?)\)?", low)
    if m_sqrt:
        num = float(m_sqrt.group(1))
        if num < 0:
            return "The square root of a negative number is an imaginary number (not a real number)."
        return f"The square root of {_fmt_num(num)} is {_fmt_num(math.sqrt(num))}."

    # Squared / cubed
    m_sq = re.search(r"\b(\d+(?:\.\d+)?)\s+squared\b", low)
    if m_sq:
        n = float(m_sq.group(1))
        return f"{_fmt_num(n)} squared ({_fmt_num(n)} * {_fmt_num(n)}) equals {_fmt_num(n * n)}."

    # Word arithmetic: "what is 45 times 12", "123 plus 456", "100 divided by 4"
    expr_text = low
    for prefix in ("what is ", "calculate ", "compute ", "solve ", "evaluate ", "how much is "):
        if expr_text.startswith(prefix):
            expr_text = expr_text[len(prefix):].strip()
    expr_text = (
        expr_text.replace("multiplied by", "*")
        .replace("divided by", "/")
        .replace("times", "*")
        .replace("plus", "+")
        .replace("minus", "-")
        .replace("into", "*")
        .replace("x", "*")
        .replace("^", "**")
    )
    if re.fullmatch(r"[\d\.\s\+\-\*/\(\)]+", expr_text) and any(op in expr_text for op in "+-*/"):
        try:
            tree = ast.parse(expr_text, mode="eval")
            val = _eval_ast(tree)
            return f"The answer is {_fmt_num(val)}."
        except ZeroDivisionError:
            return "Division by zero is undefined."
        except Exception:
            pass
    return None


# ────────────────────── KNOWLEDGE & MEMORY RETRIEVAL ─────────────────────────

class KainKnowledgeIndex:
    """Fast local retrieval over KAIN's verified QA corpora and user-taught facts."""

    def __init__(self) -> None:
        self.entries: List[Dict[str, str]] = []
        self.entry_kws: List[set[str]] = []
        self.reload()

    def reload(self) -> None:
        seen = set()
        items: List[Dict[str, str]] = []
        for path in (RETEACH_PATH, CORPUS_PATH):
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    for row in data:
                        p = str(row.get("prompt", "")).strip()
                        r = str(row.get("response", "")).strip()
                        if p and r and p.lower() not in seen:
                            seen.add(p.lower())
                            items.append({"prompt": p, "response": r})
                except Exception:
                    pass
        self.entries = items
        self.entry_kws = [_tokenize_kw(it["prompt"]) for it in items]

    def add_fact(self, prompt: str, response: str) -> None:
        self.entries.insert(0, {"prompt": prompt.strip(), "response": response.strip()})
        self.entry_kws.insert(0, _tokenize_kw(prompt))

    def search(self, query: str, min_score: float = 0.52) -> Optional[Tuple[float, Dict[str, str]]]:
        q_low = query.strip().lower().rstrip("?.!")
        for it in self.entries:
            if it["prompt"].strip().lower().rstrip("?.!") == q_low:
                return (1.0, it)

        q_kws = _tokenize_kw(query)
        if not q_kws:
            return None

        best_score = 0.0
        best_item: Optional[Dict[str, str]] = None
        for kws, it in zip(self.entry_kws, self.entries):
            if not kws:
                continue
            inter = q_kws & kws
            if not inter:
                continue
            # Symmetric overlap (F1-like) so short partial matches don't false-trigger
            recall = len(inter) / len(q_kws)
            precision = len(inter) / len(kws)
            score = (2 * recall * precision) / (recall + precision)
            if score > best_score:
                best_score = score
                best_item = it

        if best_item is not None and best_score >= min_score:
            return (best_score, best_item)
        return None


def looks_garbled(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return True
    low = text.lower()
    for bad in ("t: oumbers", "\nin:", "ouser:", "oassistant:", "(empty output)"):
        if bad in low:
            return True
    return False
