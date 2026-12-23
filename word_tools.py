"""Explicit word transformations for Smart Chat. Never execute the result."""
import re
from decimal import Decimal


def compare_numbers(prompt: str) -> str | None:
    """Answer explicit numeric comparisons without floating-point rounding."""
    number = r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))"
    match = re.fullmatch(
        rf"(?:which|what) (?:is|number is) (larger|greater|bigger|smaller|less|lower)"
        rf"\s*[,:]?\s*{number}\s+(?:or|and|versus|vs\.?)\s+{number}"
        r"\s*[?.]?(?:\s+reply with (?:just )?the number\.?)?",
        prompt.strip(), flags=re.IGNORECASE)
    if not match:
        return None
    operation, left, right = match.groups()
    low = operation.casefold() in {"smaller","less","lower"}
    a,b = Decimal(left),Decimal(right)
    if a == b:
        return "Both numbers are equal."
    return left if (a < b) == low else right


def transform(prompt: str) -> str | None:
    match = re.fullmatch(
        r"(repeat exactly|reverse the word order|return only the (first|last) word):[ \t]*(.+)",
        prompt, flags=re.IGNORECASE)
    if match is None:
        return compare_numbers(prompt)
    operation, position, text = match.groups()
    words = text.split()
    if not words:
        return None
    if position:
        return words[0 if position.lower()=="first" else -1]
    if operation.lower().startswith("repeat"):
        return text
    return " ".join(reversed(words))
