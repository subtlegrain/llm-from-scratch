"""Store weights in 8 bits instead of 32: a quarter of the memory, and a little less exact."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


@dataclass(frozen=True)
class Small:
    """Whole numbers from -127 to 127, and one scale for each row to turn them back."""

    whole: NDArray[np.int8]
    scale: NDArray[np.float32]

    @classmethod
    def of(cls, w: Array) -> "Small":
        # One scale for each row. With one for the whole table, a single large weight
        # would push all small ones to zero.
        scale = np.abs(w).max(axis=1, keepdims=True) / 127
        scale = np.where(scale == 0, 1, scale).astype(np.float32)
        return cls(np.round(w / scale).astype(np.int8), np.asarray(scale, np.float32))

    def back(self) -> Array:
        return np.asarray(self.whole * self.scale, dtype=np.float32)

    def rows(self, ids: Array) -> Array:
        return np.asarray(self.whole[ids] * self.scale[ids], dtype=np.float32)

    @property
    def nbytes(self) -> int:
        return self.whole.nbytes + self.scale.nbytes


def shrink(weights: dict[str, Array]) -> dict[str, Array | Small]:
    """Only the big tables. Biases and norms are tiny, and the model is sensitive to them."""
    return {k: Small.of(w) if w.ndim == 2 else w for k, w in weights.items()}


def size(weights: dict[str, Array | Small] | dict[str, Array]) -> int:
    return sum(w.nbytes for w in weights.values())
