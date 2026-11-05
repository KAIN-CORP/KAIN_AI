"""Bounded, in-process conversation memory."""

from collections import deque


class ShortTermMemory:
    def __init__(self, max_items: int = 20) -> None:
        self.items: deque[dict[str, str]] = deque(maxlen=max_items)

    def add(self, role: str, text: str) -> None:
        self.items.append({"role": role, "text": text[:4000]})

    def get(self) -> list[dict[str, str]]:
        return list(self.items)

