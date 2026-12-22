"""Answer many requests at once. A finished one makes room for the next straight away."""

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from llm_from_scratch.engine import Engine
from llm_from_scratch.sample import chances, draw


@dataclass
class Request:
    prompt: Sequence[int]
    count: int
    temperature: float = 0.0
    seed: int = 0
    stop: int | None = None  # a token that ends the text
    out: list[int] = field(default_factory=list)


def serve(engine: Engine, requests: Iterable[Request], places: int) -> int:
    """Fill in every request's `out`. Returns how many times the model ran."""
    waiting, cache, runs = deque(requests), engine.new_cache(places), 0
    if any(not 0 < len(r.prompt) < engine.context or r.count < 1 for r in waiting):
        raise ValueError("a prompt is empty or too long, or a request asks for no tokens")
    seats: dict[int, tuple[Request, np.random.Generator]] = {}

    def choose(place: int, scores: np.ndarray) -> None:
        r, rng = seats[place]
        r.out.append(int(draw(chances(scores, r.temperature), rng)))
        full = len(r.prompt) + len(r.out) >= engine.context
        if len(r.out) >= r.count or r.out[-1] == r.stop or full:
            del seats[place]

    while waiting or seats:
        for place in range(places):
            while place not in seats and waiting:
                r = waiting.popleft()
                seats[place] = (r, np.random.default_rng(r.seed))
                cache.length[place] = 0  # what the last text left behind is never looked at
                # The prompt goes in alone, because prompts differ in length.
                scores = engine.forward(np.array([r.prompt]), cache, np.array([place]))
                runs += 1
                choose(place, scores[0, -1])
        if seats:
            rows = np.array(sorted(seats))
            last = np.array([[seats[place][0].out[-1]] for place in rows])
            scores = engine.forward(last, cache, rows)
            runs += 1
            for place, row in zip(rows.tolist(), scores[:, -1], strict=True):
                choose(place, row)
    return runs
