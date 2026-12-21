"""Byte-level BPE tokenizer: turns text into numbers a model can read, and back."""

import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

# A word with its leading space, a run of punctuation, or a run of spaces. Every character
# matches one of the three, so splitting never loses text.
CHUNK = re.compile(r" ?\w+| ?[^\w\s]+|\s+")

Pair = tuple[int, int]


def merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every `pair` in `ids` with `new_id`, scanning left to right."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges: list[Pair] | None = None) -> None:
        self.merges = merges or []
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "Tokenizer":
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256, one token for each byte")
        # Count each distinct chunk once, so a common word is merged once, not thousands of times.
        counts = Counter(CHUNK.findall(text))
        words = [(list(chunk.encode()), n) for chunk, n in counts.items()]
        merges: list[Pair] = []
        while 256 + len(merges) < vocab_size:
            pairs: Counter[Pair] = Counter()
            for ids, n in words:
                for pair in pairwise(ids):
                    pairs[pair] += n
            if not pairs:
                break
            # Break ties by the pair itself, so training twice gives the same tokenizer.
            best = max(pairs, key=lambda p: (pairs[p], p))
            words = [(merge(ids, best, 256 + len(merges)), n) for ids, n in words]
            merges.append(best)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in CHUNK.findall(text):
            if chunk not in self._cache:
                self._cache[chunk] = self._encode_chunk(chunk)
            out.extend(self._cache[chunk])
        return out

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode())
        while len(ids) > 1:
            # Apply merges in the order they were learned, not in the order they appear.
            pair = min(pairwise(ids), key=lambda p: self.rank.get(p, len(self.rank)))
            if pair not in self.rank:
                break
            ids = merge(ids, pair, 256 + self.rank[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        # A model can stop halfway through a character, so bad bytes become a marker, not a crash.
        return b"".join(self.vocab[i] for i in ids).decode(errors="replace")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"merges": self.merges}))

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        return cls([(a, b) for a, b in json.loads(path.read_text())["merges"]])
