"""Self-expanding byte-level subword tokenizer.

Design
------
* Ids ``0..2`` are special tokens (``<pad>``, ``<bos>``, ``<eos>``).
* Ids ``3..258`` are the 256 raw byte values.  Because every string can be
  expressed as bytes, ``encode`` can never fail and there is no ``<unk>``.
* Novel Unicode characters seen in the stream are promoted to first-class
  single tokens (``expand_vocab``), so e.g. "°" costs one token instead of two.
* Frequent adjacent pairs are merged BPE-style into new subword tokens.
* The vocabulary is strictly *append-only*: an id never changes meaning once
  assigned.  Token sequences stored in a replay buffer therefore remain valid
  (they still decode to the same text) after the vocabulary grows.  Only the
  *segmentation* of new text can change, which is harmless.
"""

from __future__ import annotations

import heapq
import json
import os
import re
import tempfile
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS: Tuple[str, ...] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN)
NUM_SPECIAL = len(SPECIAL_TOKENS)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = NUM_SPECIAL
FORMAT_VERSION = 1

# Pre-tokenisation: merges never cross these boundaries (words keep a leading
# space, punctuation runs and whitespace runs are separate pieces).  The four
# alternatives together cover every possible character.
_PRETOKEN_PATTERN = re.compile(r" ?\w+| ?[^\w\s]+|\s+(?!\S)|\s+")


def _merge_pair(ids: Sequence[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Replace every non-overlapping occurrence of ``pair`` in ``ids`` by ``new_id``."""
    out: List[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class DynamicTokenizer:
    """Append-only byte-level BPE tokenizer that grows with the data stream."""

    def __init__(
        self,
        max_vocab_size: int = 32768,
        min_pair_freq: int = 2,
        max_merges_per_expand: int = 64,
        learn_merges: bool = True,
        add_new_chars: bool = True,
        cache_limit: int = 200_000,
    ) -> None:
        if max_vocab_size < NUM_SPECIAL + 256:
            raise ValueError("max_vocab_size must be at least 259 (specials + 256 bytes)")
        if min_pair_freq < 1:
            raise ValueError("min_pair_freq must be >= 1")
        if max_merges_per_expand < 0:
            raise ValueError("max_merges_per_expand must be >= 0")
        if cache_limit < 0:
            raise ValueError("cache_limit must be >= 0")
        self._max_vocab_size = max_vocab_size
        self._min_pair_freq = min_pair_freq
        self._max_merges = max_merges_per_expand
        self._learn_merges = learn_merges
        self._add_new_chars = add_new_chars
        self._cache_limit = cache_limit
        self._reset_tables()

    # ------------------------------------------------------------------ #
    # Basic properties
    # ------------------------------------------------------------------ #
    def _reset_tables(self) -> None:
        self._id_to_bytes: List[bytes] = [b""] * NUM_SPECIAL + [bytes([i]) for i in range(256)]
        self._bytes_to_id: Dict[bytes, int] = {bytes([i]): BYTE_OFFSET + i for i in range(256)}
        self._merge_rank: Dict[Tuple[int, int], int] = {}
        self._merge_list: List[Tuple[int, int, int]] = []
        self._parents: Dict[int, Tuple[int, ...]] = {}
        self._cache: Dict[str, Tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_bytes)

    @property
    def max_vocab_size(self) -> int:
        return self._max_vocab_size

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return f"DynamicTokenizer(vocab_size={self.vocab_size}, merges={len(self._merge_list)})"

    def configure_growth(
        self, max_merges_per_expand: Optional[int] = None, add_new_chars: Optional[bool] = None
    ) -> None:
        """Tune how aggressively the vocabulary keeps growing (0 merges = frozen subwords)."""
        if max_merges_per_expand is not None:
            if max_merges_per_expand < 0:
                raise ValueError("max_merges_per_expand must be >= 0")
            self._max_merges = max_merges_per_expand
        if add_new_chars is not None:
            self._add_new_chars = add_new_chars

    def token_bytes(self, token_id: int) -> bytes:
        """Raw bytes represented by a token id (empty for special tokens)."""
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("token_id must be an integer")
        if token_id < 0 or token_id >= self.vocab_size:
            raise ValueError(f"token id {token_id} is outside the vocabulary (size {self.vocab_size})")
        return self._id_to_bytes[token_id]

    def parents_since(self, old_vocab_size: int) -> Dict[int, Tuple[int, ...]]:
        """Constituent token ids for every token created at or after ``old_vocab_size``.

        The network uses this to initialise the embedding of a new token as the
        mean of the embeddings of its parts.
        """
        return {i: self._parents[i] for i in range(old_vocab_size, self.vocab_size) if i in self._parents}

    # ------------------------------------------------------------------ #
    # Encoding / decoding
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sanitize(text: str) -> str:
        """Drop unencodable code points (e.g. lone surrogates from broken scrapes)."""
        return text.encode("utf-8", errors="replace").decode("utf-8")

    def _char_ids(self, ch: str) -> List[int]:
        raw = ch.encode("utf-8")
        if len(raw) > 1:
            tid = self._bytes_to_id.get(raw)
            if tid is not None:
                return [tid]
        return [BYTE_OFFSET + b for b in raw]

    def _apply_merges(self, ids: List[int]) -> List[int]:
        if not self._merge_rank:
            return ids
        while len(ids) > 1:
            best_rank: Optional[int] = None
            best_pair: Optional[Tuple[int, int]] = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self._merge_rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            ids = _merge_pair(ids, best_pair, best_rank)
        return ids

    def _encode_piece(self, piece: str) -> Tuple[int, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids: List[int] = []
        for ch in piece:
            ids.extend(self._char_ids(ch))
        result = tuple(self._apply_merges(ids))
        if self._cache_limit:
            if len(self._cache) >= self._cache_limit:
                self._cache.clear()
            self._cache[piece] = result
        return result

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Convert text to token ids.  Never fails: unknown text falls back to bytes."""
        ids: List[int] = []
        if add_bos:
            ids.append(BOS_ID)
        for piece in _PRETOKEN_PATTERN.findall(self._sanitize(text)):
            ids.extend(self._encode_piece(piece))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, tokens: Iterable[int], skip_special: bool = True) -> str:
        """Convert token ids back to text (invalid UTF-8 is replaced, never raised)."""
        chunks: List[bytes] = []
        limit = len(self._id_to_bytes)
        for t in tokens:
            t = int(t)
            if t < 0 or t >= limit:
                raise ValueError(f"token id {t} is outside the vocabulary (size {limit})")
            if t < NUM_SPECIAL:
                if not skip_special:
                    chunks.append(SPECIAL_TOKENS[t].encode("utf-8"))
                continue
            chunks.append(self._id_to_bytes[t])
        return b"".join(chunks).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # Vocabulary growth
    # ------------------------------------------------------------------ #
    def _add_token(self, raw: bytes, parents: Tuple[int, ...]) -> int:
        new_id = len(self._id_to_bytes)
        self._id_to_bytes.append(raw)
        self._bytes_to_id[raw] = new_id
        self._parents[new_id] = parents
        return new_id

    def expand_vocab(self, new_text: str, max_new_merges: Optional[int] = None) -> int:
        """Adapt the vocabulary to ``new_text``.

        1. Every novel multi-byte character becomes a single token.
        2. Up to ``max_new_merges`` (default: ``max_merges_per_expand``) new BPE
           merges are learned from the pair statistics of ``new_text``.

        Returns the number of tokens appended.  Existing ids never change.
        Use a large ``max_new_merges`` once on a representative sample to
        bootstrap a full-size vocabulary before large-scale training.
        """
        text = self._sanitize(new_text)
        start = len(self._id_to_bytes)

        if max_new_merges is not None and max_new_merges < 0:
            raise ValueError("max_new_merges must be >= 0")

        if self._add_new_chars:
            for ch in sorted(set(text)):
                raw = ch.encode("utf-8")
                if len(raw) > 1 and raw not in self._bytes_to_id:
                    if len(self._id_to_bytes) >= self._max_vocab_size:
                        break
                    self._add_token(raw, tuple(BYTE_OFFSET + b for b in raw))
            if len(self._id_to_bytes) != start:
                self._cache.clear()

        budget = self._max_merges if max_new_merges is None else max_new_merges
        if self._learn_merges and budget > 0:
            self._learn_merges_from(text, budget)

        added = len(self._id_to_bytes) - start
        if added:
            self._cache.clear()
        return added

    def _learn_merges_from(self, text: str, max_merges: int) -> None:
        """Incremental BPE learner: heap of pair counts + pair -> word index.

        Only words that contain the merged pair are touched per merge, so
        learning tens of thousands of merges on large samples stays tractable.
        """
        piece_counts = Counter(_PRETOKEN_PATTERN.findall(text))
        words: List[List[int]] = []
        freqs: List[int] = []
        for piece, count in piece_counts.items():
            ids = list(self._encode_piece(piece))
            if len(ids) > 1:
                words.append(ids)
                freqs.append(count)
        if not words:
            return

        pair_counts: Dict[Tuple[int, int], int] = {}
        where: Dict[Tuple[int, int], Set[int]] = {}
        for wi, ids in enumerate(words):
            freq = freqs[wi]
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                where.setdefault(pair, set()).add(wi)

        min_freq = self._min_pair_freq
        heap: List[Tuple[int, int, int]] = [
            (-count, pair[0], pair[1]) for pair, count in pair_counts.items() if count >= min_freq
        ]
        heapq.heapify(heap)

        merges_done = 0
        while heap and merges_done < max_merges and len(self._id_to_bytes) < self._max_vocab_size:
            neg_count, a, b = heapq.heappop(heap)
            pair = (a, b)
            current = pair_counts.get(pair, 0)
            if current != -neg_count:
                if current >= min_freq:
                    heapq.heappush(heap, (-current, a, b))
                continue
            if current < min_freq:
                continue

            raw = self._id_to_bytes[a] + self._id_to_bytes[b]
            if raw in self._bytes_to_id:  # same bytes already reachable another way
                pair_counts[pair] = 0
                continue
            new_id = self._add_token(raw, pair)
            self._merge_rank[pair] = new_id
            self._merge_list.append((a, b, new_id))
            merges_done += 1

            touched: Set[Tuple[int, int]] = set()
            for wi in list(where.get(pair, ())):
                ids = words[wi]
                freq = freqs[wi]
                for old_pair in zip(ids, ids[1:]):
                    pair_counts[old_pair] -= freq
                    touched.add(old_pair)
                merged = _merge_pair(ids, pair, new_id)
                words[wi] = merged
                for new_pair in zip(merged, merged[1:]):
                    pair_counts[new_pair] = pair_counts.get(new_pair, 0) + freq
                    where.setdefault(new_pair, set()).add(wi)
                    touched.add(new_pair)
            where.pop(pair, None)
            for touched_pair in touched:
                count = pair_counts.get(touched_pair, 0)
                if count >= min_freq:
                    heapq.heappush(heap, (-count, touched_pair[0], touched_pair[1]))

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def to_state(self) -> Dict[str, Any]:
        """JSON-compatible snapshot of the full tokenizer."""
        return {
            "version": FORMAT_VERSION,
            "specials": list(SPECIAL_TOKENS),
            "config": {
                "max_vocab_size": self._max_vocab_size,
                "min_pair_freq": self._min_pair_freq,
                "max_merges_per_expand": self._max_merges,
                "learn_merges": self._learn_merges,
                "add_new_chars": self._add_new_chars,
                "cache_limit": self._cache_limit,
            },
            "tokens": [tok.hex() for tok in self._id_to_bytes[NUM_SPECIAL:]],
            "parents": {str(k): list(v) for k, v in self._parents.items()},
            "merges": [list(m) for m in self._merge_list],
        }

    def _restore(self, state: Dict[str, Any]) -> None:
        """Validate a serialized vocabulary completely before replacing live state."""
        if not isinstance(state, dict):
            raise ValueError("vocabulary state must be a JSON object")
        if state.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer format version: {state.get('version')!r}")
        if list(state.get("specials", [])) != list(SPECIAL_TOKENS):
            raise ValueError("special-token layout in file does not match this tokenizer")

        try:
            raw_tokens = state["tokens"]
            raw_config = state["config"]
            raw_parents = state["parents"]
            raw_merges = state["merges"]
            if not isinstance(raw_tokens, list) or not isinstance(raw_config, dict):
                raise TypeError
            if not isinstance(raw_parents, dict) or not isinstance(raw_merges, list):
                raise TypeError
            tokens = [bytes.fromhex(value) for value in raw_tokens]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("vocabulary state is missing or has invalid fields") from exc
        if tokens[:256] != [bytes([i]) for i in range(256)]:
            raise ValueError("vocabulary file is corrupt: base byte tokens are missing")
        if len(tokens) < 256 or any(not token for token in tokens):
            raise ValueError("vocabulary file is corrupt: token byte strings must be non-empty")
        bytes_to_id = {tok: i + NUM_SPECIAL for i, tok in enumerate(tokens)}
        if len(bytes_to_id) != len(tokens):
            raise ValueError("vocabulary file is corrupt: duplicate tokens")

        cfg = raw_config
        try:
            max_vocab_size = int(cfg["max_vocab_size"])
            min_pair_freq = int(cfg["min_pair_freq"])
            max_merges = int(cfg["max_merges_per_expand"])
            cache_limit = int(cfg["cache_limit"])
            learn_merges = cfg["learn_merges"]
            add_new_chars = cfg["add_new_chars"]
            if not isinstance(learn_merges, bool) or not isinstance(add_new_chars, bool):
                raise ValueError
            if max_vocab_size < NUM_SPECIAL + len(tokens):
                raise ValueError
            if min_pair_freq < 1 or max_merges < 0 or cache_limit < 0:
                raise ValueError
            parents = {int(k): tuple(int(x) for x in v) for k, v in raw_parents.items()}
            merges = [tuple(int(x) for x in entry) for entry in raw_merges]
            if any(len(entry) != 3 for entry in merges):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("vocabulary configuration or metadata is invalid") from exc

        vocab_size = NUM_SPECIAL + len(tokens)
        id_to_bytes = [b""] * NUM_SPECIAL + tokens
        if set(parents) != set(range(NUM_SPECIAL + 256, vocab_size)):
            raise ValueError("vocabulary file is corrupt: parent metadata is incomplete")
        for token_id, parent_ids in parents.items():
            if not parent_ids or any(parent < NUM_SPECIAL or parent >= token_id for parent in parent_ids):
                raise ValueError("vocabulary file is corrupt: invalid token parent references")
            if b"".join(id_to_bytes[parent] for parent in parent_ids) != id_to_bytes[token_id]:
                raise ValueError("vocabulary file is corrupt: parent bytes do not match token bytes")

        merge_rank: Dict[Tuple[int, int], int] = {}
        previous_new_id = NUM_SPECIAL + 255
        for a, b, new_id in merges:
            pair = (a, b)
            if (a < NUM_SPECIAL or b < NUM_SPECIAL or a >= new_id or b >= new_id
                    or new_id <= previous_new_id or new_id >= vocab_size
                    or pair in merge_rank):
                raise ValueError("vocabulary file is corrupt: invalid BPE merge ordering")
            if id_to_bytes[a] + id_to_bytes[b] != id_to_bytes[new_id] or parents.get(new_id) != pair:
                raise ValueError("vocabulary file is corrupt: merge does not match token bytes")
            merge_rank[pair] = new_id
            previous_new_id = new_id

        self._max_vocab_size = max_vocab_size
        self._min_pair_freq = min_pair_freq
        self._max_merges = max_merges
        self._learn_merges = learn_merges
        self._add_new_chars = add_new_chars
        self._cache_limit = cache_limit
        self._id_to_bytes = id_to_bytes
        self._bytes_to_id = bytes_to_id
        self._parents = parents
        self._merge_list = merges
        self._merge_rank = merge_rank
        self._cache = {}

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "DynamicTokenizer":
        tok = cls()
        tok._restore(state)
        return tok

    def save_vocab(self, path: str) -> None:
        """Write the vocabulary to a local JSON file (atomic replace)."""
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".tokenizer-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.to_state(), handle, ensure_ascii=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def load_vocab(self, path: str) -> None:
        """Replace this tokenizer's state with the contents of a JSON vocab file."""
        with open(path, "r", encoding="utf-8") as handle:
            self._restore(json.load(handle))
