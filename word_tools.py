"""Explicit word transformations for Smart Chat. Never execute the result."""
import re


def transform(prompt: str) -> str | None:
    match = re.fullmatch(
        r"(repeat exactly|reverse the word order|return only the (first|last) word):[ \t]*(.+)",
        prompt, flags=re.IGNORECASE)
    if match is None:
        return None
    operation, position, text = match.groups()
    words = text.split()
    if not words:
        return None
    if position:
        return words[0 if position.lower()=="first" else -1]
    if operation.lower().startswith("repeat"):
        return text
    return " ".join(reversed(words))
