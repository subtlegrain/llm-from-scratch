"""Run the model with NumPy only: no PyTorch, and nothing hidden."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from llm_from_scratch.quant import Small
from llm_from_scratch.sample import chances, draw

Array = NDArray[Any]
Weights = dict[str, Array | Small] | dict[str, Array]


class Cache:
    """What every earlier token offered to later ones, so it is worked out only once."""

    def __init__(self, layers: int, rows: int, heads: int, context: int, size: int) -> None:
        shape = (layers, rows, heads, context, size)
        self.k, self.v = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        self.length = np.zeros(rows, dtype=int)  # texts in one batch can differ in length


class Engine:
    def __init__(self, weights: Weights, heads: int) -> None:
        self.w, self.heads = weights, heads
        self.vocab, self.width = self._shape("token.weight")
        self.context = self._shape("place.weight")[0]
        self.layers = sum(name.endswith("norm1.weight") for name in weights)

    @classmethod
    def load(cls, folder: Path) -> "Engine":
        with np.load(folder / "weights.npz") as file:
            weights = {name: file[name] for name in file.files}
        return cls(weights, json.loads((folder / "config.json").read_text())["heads"])

    def new_cache(self, rows: int = 1) -> Cache:
        return Cache(self.layers, rows, self.heads, self.context, self.width // self.heads)

    def forward(
        self, tokens: Array, cache: Cache | None = None, rows: Array | None = None
    ) -> Array:
        """Scores for the next token after every position. `rows` says which texts of the
        cache these are; without a cache the whole text is worked out again."""
        batch, time = tokens.shape
        cache = cache or self.new_cache(batch)
        rows = np.arange(batch) if rows is None else rows
        place = cache.length[rows][:, None] + np.arange(time)
        if place.max() >= self.context:
            raise ValueError(f"the model sees at most {self.context} tokens")
        total = int(place.max()) + 1
        # Text by text, position by position: may this token look at that one?
        seen = np.arange(total) <= place[:, :, None]

        x = self._rows("token.weight", tokens) + self._rows("place.weight", place)
        for i in range(self.layers):
            name = f"blocks.{i}."
            y = self._linear(name + "attention.qkv", self._norm(name + "norm1", x))
            q, k, v = (
                part.reshape(batch, time, self.heads, -1).transpose(0, 2, 1, 3)
                for part in np.split(y, 3, axis=2)
            )
            at = (rows[:, None], slice(None), place)
            cache.k[i][at], cache.v[i][at] = k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
            keys, values = cache.k[i][rows, :, :total], cache.v[i][rows, :, :total]
            scores = q @ keys.swapaxes(-1, -2) / np.float32((self.width // self.heads) ** 0.5)
            scores = np.where(seen[:, None], scores, -np.inf)
            mixed = _softmax(scores) @ values
            mixed = mixed.transpose(0, 2, 1, 3).reshape(batch, time, self.width)
            x = x + self._linear(name + "attention.out", mixed)
            y = self._linear(name + "up", self._norm(name + "norm2", x))
            x = x + self._linear(name + "down", _gelu(y))
        cache.length[rows] += time
        return np.asarray(self._norm("norm", x) @ self._table("token.weight").T)

    def generate(
        self,
        prompt: Sequence[int],
        count: int,
        *,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int = 0,
        use_cache: bool = True,
    ) -> list[int]:
        """Add up to `count` tokens. It stops early when the model's memory is full."""
        if not prompt:
            raise ValueError("the prompt needs at least one token")
        tokens, rng, cache = list(prompt), np.random.default_rng(seed), self.new_cache()
        for step in range(min(count, self.context - len(prompt))):
            if use_cache:
                scores = self.forward(np.array([tokens if step == 0 else tokens[-1:]]), cache)
            else:
                scores = self.forward(np.array([tokens]))
            p = chances(scores[0, -1], temperature, top_k, top_p)
            tokens.append(int(draw(p, rng)))
        return tokens[len(prompt) :]

    def _shape(self, name: str) -> tuple[int, int]:
        w = self.w[name]
        shape = w.whole.shape if isinstance(w, Small) else w.shape
        return int(shape[0]), int(shape[1])

    def _table(self, name: str) -> Array:
        w = self.w[name]
        return w.back() if isinstance(w, Small) else w

    def _rows(self, name: str, ids: Array) -> Array:
        w = self.w[name]
        return w.rows(ids) if isinstance(w, Small) else np.asarray(w[ids])

    def _linear(self, name: str, x: Array) -> Array:
        return np.asarray(x @ self._table(name + ".weight").T + self._table(name + ".bias"))

    def _norm(self, name: str, x: Array) -> Array:
        """Give every token the same average and spread, then let the model choose its own."""
        mean, spread = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        scaled = (x - mean) / np.sqrt(spread + 1e-5)
        return np.asarray(scaled * self._table(name + ".weight") + self._table(name + ".bias"))


def _softmax(x: Array) -> Array:
    e = np.exp(x - x.max(-1, keepdims=True))
    return np.asarray(e / e.sum(-1, keepdims=True))


def _gelu(x: Array) -> Array:
    root = np.float32((2 / np.pi) ** 0.5)
    return np.asarray(0.5 * x * (1 + np.tanh(root * (x + np.float32(0.044715) * x * x * x))))
