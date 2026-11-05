"""Small byte-pair tokenizer trained from text, with KAIN chat markers."""

from __future__ import annotations

import json
from pathlib import Path

SPECIAL_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>", "<|tool_call|>", "<|tool_result|>", "<|end|>"]


class BPETokenizer:
    """A simple byte-level BPE tokenizer; no pretrained vocabulary is used."""

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = merges or []
        self.special_to_id = {token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)}
        self.id_to_special = {value: key for key, value in self.special_to_id.items()}
        self.merge_to_id = {pair: 262 + i for i, pair in enumerate(self.merges)}
        self.id_to_merge = {value: pair for pair, value in self.merge_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return 262 + len(self.merges)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> "BPETokenizer":
        if vocab_size < 262:
            raise ValueError("vocab_size must be at least 262 to include bytes and special tokens")
        sequence = list(text.encode("utf-8"))
        merges: list[tuple[int, int]] = []
        for _ in range(vocab_size - 262):
            counts: dict[tuple[int, int], int] = {}
            for pair in zip(sequence, sequence[1:]):
                counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            pair, frequency = max(counts.items(), key=lambda item: (item[1], item[0]))
            if frequency < 2:
                break
            new_id = 262 + len(merges)
            merged: list[int] = []
            index = 0
            while index < len(sequence):
                if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(sequence[index])
                    index += 1
            sequence = merged
            merges.append(pair)
        return cls(merges)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        if not add_special_tokens:
            pieces = [(text, None)]
        else:
            pieces = []
            remaining = text
            while remaining:
                hits = [(remaining.find(token), token) for token in SPECIAL_TOKENS if token in remaining]
                if not hits:
                    pieces.append((remaining, None))
                    break
                index, token = min(hits, key=lambda hit: hit[0])
                if index:
                    pieces.append((remaining[:index], None))
                pieces.append((token, token))
                remaining = remaining[index + len(token):]
        for value, special in pieces:
            if special is not None:
                ids.append(self.special_to_id[special])
                continue
            encoded = list(value.encode("utf-8"))
            for pair, token_id in self.merge_to_id.items():
                merged: list[int] = []
                i = 0
                while i < len(encoded):
                    if i + 1 < len(encoded) and (encoded[i], encoded[i + 1]) == pair:
                        merged.append(token_id)
                        i += 2
                    else:
                        merged.append(encoded[i])
                        i += 1
                encoded = merged
            ids.extend(encoded)
        return ids

    def decode(self, ids: list[int]) -> str:
        output = bytearray()
        pieces: list[str] = []
        for token_id in ids:
            if token_id in self.id_to_special:
                if output:
                    pieces.append(output.decode("utf-8", errors="replace"))
                    output.clear()
                pieces.append(self.id_to_special[token_id])
            elif token_id in self.id_to_merge:
                # Expand a merged token into the original bytes.
                stack = [token_id]
                while stack:
                    current = stack.pop()
                    pair = self.id_to_merge.get(current)
                    if pair is None:
                        if current < 256:
                            output.append(current)
                    else:
                        stack.extend(reversed(pair))
            elif 0 <= token_id < 256:
                output.append(token_id)
        if output:
            pieces.append(output.decode("utf-8", errors="replace"))
        return "".join(pieces)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": 1, "merges": self.merges}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([tuple(pair) for pair in data["merges"]])

