"""Choose the next token from the model's scores."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


def chances(
    scores: Array, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None
) -> Array:
    """Turn scores into chances that add up to 1. Works on one row of scores or on many."""
    if temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("temperature cannot be negative, and top_k must be at least 1")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be above 0 and at most 1")
    scores = np.asarray(scores, dtype=np.float64)
    if temperature == 0:  # always the best one
        return np.asarray(np.eye(scores.shape[-1])[scores.argmax(-1)])
    p = np.exp((scores - scores.max(-1, keepdims=True)) / temperature)
    p /= p.sum(-1, keepdims=True)
    order = np.argsort(-p, axis=-1, kind="stable")
    ranked = np.take_along_axis(p, order, -1)
    keep = np.ones_like(ranked, dtype=bool)
    if top_k is not None:
        keep[..., top_k:] = False
    if top_p is not None:
        # Keep a token if the ones before it have not reached top_p yet. So one always stays.
        ranked_now = ranked * keep
        ranked_now /= ranked_now.sum(-1, keepdims=True)
        keep &= ranked_now.cumsum(-1) - ranked_now < top_p
    out = np.zeros_like(p)
    np.put_along_axis(out, order, ranked * keep, -1)
    return np.asarray(out / out.sum(-1, keepdims=True))


def draw(p: Array, rng: np.random.Generator) -> Array:
    """One token for each row: a random point on a line that is divided by the chances."""
    point = rng.random((*p.shape[:-1], 1))
    # Rounding can leave the end of the line just below 1, so the last step is set to 1.
    line = p.cumsum(-1) / p.sum(-1, keepdims=True)
    return np.asarray((point < line).argmax(-1))
