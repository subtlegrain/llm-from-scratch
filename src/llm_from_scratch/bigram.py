"""The simplest language model: it only knows which token tends to follow which."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


class Bigram:
    def __init__(self, tokens: NDArray[Any], vocab: int, extra: float = 0.05) -> None:
        pairs = tokens[:-1].astype(np.int64) * vocab + tokens[1:]
        self.count = np.bincount(pairs, minlength=vocab * vocab).reshape(vocab, vocab)
        self.total = self.count.sum(axis=1)
        self.vocab, self.extra = vocab, extra  # a little for every pair, so none is impossible

    def loss(self, tokens: NDArray[Any]) -> float:
        """How surprised it is by real text, on the same scale as the transformer's loss."""
        now, after = tokens[:-1].astype(np.int64), tokens[1:].astype(np.int64)
        chance = (self.count[now, after] + self.extra) / (self.total[now] + self.extra * self.vocab)
        return float(-np.log(chance).mean())
