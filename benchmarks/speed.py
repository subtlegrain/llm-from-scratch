"""Measure the engine: the cache, 8-bit weights, and many requests at once.

uv run python benchmarks/speed.py data/stories cache     # or: eight, batch
"""

import json
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from llm_from_scratch.batch import Request, serve
from llm_from_scratch.engine import Engine
from llm_from_scratch.quant import shrink, size
from llm_from_scratch.tokenizer import Tokenizer

folder, what = Path(sys.argv[1]), sys.argv[2]
engine = Engine.load(folder)
tokens = np.load(folder / "tokens.npy")
held = tokens[int(len(tokens) * 0.95) :].astype(int)
results = folder / "speed.json"


def middle(run: Callable[[], object], times: int = 3) -> float:
    spent = []
    for _ in range(times):
        start = time.perf_counter()
        run()
        spent.append(time.perf_counter() - start)
    return sorted(spent)[times // 2]


def fastest(run: Callable[[], object], times: int) -> float:
    """Other programs can only slow a run down, so the fastest one is the least disturbed."""
    spent = []
    for _ in range(times):
        start = time.perf_counter()
        run()
        spent.append(time.perf_counter() - start)
    return min(spent)


def surprise(e: Engine, pieces: int = 60) -> float:
    n, total = e.context, 0.0
    for i in range(pieces):
        piece = held[i * n : (i + 1) * n + 1]
        s = e.forward(piece[None, :-1])[0].astype(np.float64)
        s -= s.max(-1, keepdims=True)
        chance = s[np.arange(n), piece[1:]] - np.log(np.exp(s).sum(-1))
        total -= chance.mean()
    return total / pieces


def cache() -> dict[str, object]:
    rows = []
    for count in (16, 32, 64, 128, 248):
        prompt = held[:8].tolist()
        fast = fastest(partial(engine.generate, prompt, count), 6)
        slow = fastest(partial(engine.generate, prompt, count, use_cache=False), 3)
        same = engine.generate(prompt, count) == engine.generate(prompt, count, use_cache=False)
        rows.append({"tokens": count, "cache": fast, "no cache": slow, "same text": same})
        print(rows[-1], flush=True)
    return {"cache": rows}


def eight() -> dict[str, object]:
    weights = {k: engine._table(k) for k in engine.w}
    small = Engine(shrink(weights), engine.heads)
    out = {}
    for name, e in (("32 bits", engine), ("8 bits", small)):
        spent = middle(partial(e.generate, held[:8].tolist(), 100))
        out[name] = {"bytes": size(e.w), "loss": surprise(e), "tokens a second": 100 / spent}
        print(name, out[name], flush=True)
    return {"eight": out}


def many(places: int) -> None:
    asked = [Request(held[i * 50 : i * 50 + 12].tolist(), 60) for i in range(32)]
    serve(engine, asked, places)


def batch() -> dict[str, object]:
    rows = []
    for places in (1, 4, 16):
        spent = middle(partial(many, places))
        rows.append({"at once": places, "tokens a second": 32 * 60 / spent})
        print(rows[-1], flush=True)
    return {"batch": rows}


known = json.loads(results.read_text()) if results.exists() else {}
known |= {"cache": cache, "eight": eight, "batch": batch}[what]()
results.write_text(json.dumps(known, indent=1))
if what == "cache":
    words = Tokenizer.load(folder / "tokenizer.json")
    start = words.encode("Once upon a time, a little girl named Maya found a red kite.")
    text = engine.generate(start, 180, temperature=0.8, top_p=0.95, seed=1)
    print(words.decode(start + text))
