"""Train the model on a text file.

uv run python -m llm_from_scratch.train data/stories.txt --out data/stories --steps 3000
"""

import argparse
import json
import math
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from llm_from_scratch.bigram import Bigram
from llm_from_scratch.model import GPT, Config, loss
from llm_from_scratch.tokenizer import Tokenizer

Tokens = NDArray[Any]
END = "<|endoftext|>"


def rate(step: int, steps: int, highest: float, warm: int = 100) -> float:
    """Start slowly, because the first steps are wild. End slowly, to settle."""
    if step < warm:
        return highest * (step + 1) / warm
    done = (step - warm) / max(1, steps - warm)
    return highest * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done)))


def batches(tokens: Tokens, size: int, time: int, seed: int) -> Iterator[tuple[Tensor, Tensor]]:
    """Random pieces of the text. The answer for each token is simply the one after it."""
    rng = np.random.default_rng(seed)
    while True:
        starts = rng.integers(0, len(tokens) - time, size)
        piece = torch.from_numpy(np.stack([tokens[s : s + time + 1] for s in starts]).astype(int))
        yield piece[:, :-1], piece[:, 1:]


@torch.no_grad()
def measure(model: GPT, tokens: Tokens, size: int = 32, most: int = 40) -> float:
    """The loss on text in its own order, so every measurement uses the same pieces."""
    time, device = model.config.context, next(model.parameters()).device
    count = min(most * size, (len(tokens) - 1) // time)
    if count == 0:
        raise ValueError("the text is shorter than what the model sees at once")
    piece = np.stack([tokens[i * time : (i + 1) * time + 1] for i in range(count)]).astype(int)
    every = torch.from_numpy(piece).to(device)
    losses = [loss(model(p[:, :-1]), p[:, 1:]).item() * len(p) for p in torch.split(every, size)]
    return sum(losses) / count


def train(
    model: GPT,
    data: Iterator[tuple[Tensor, Tensor]],
    steps: int,
    highest: float = 1e-3,
    show: Callable[[int, float], None] = lambda step, value: None,
) -> float:
    device = next(model.parameters()).device
    big = [p for p in model.parameters() if p.dim() == 2]
    small = [p for p in model.parameters() if p.dim() != 2]
    # Large weights are pulled towards zero, so the model does not lean on a few of them.
    groups = [{"params": big, "weight_decay": 0.1}, {"params": small, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=highest, betas=(0.9, 0.95))
    value = float("nan")
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = rate(step, steps, highest)
        x, y = next(data)
        result = loss(model(x.to(device)), y.to(device))
        optimizer.zero_grad()
        result.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # one bad batch cannot wreck it
        optimizer.step()
        if step % 100 == 0 or step == steps - 1:
            value = result.item()
            show(step, value)
    return value


def save(model: GPT, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    weights = {name: p.detach().cpu().numpy() for name, p in model.state_dict().items()}
    np.savez(folder / "weights.npz", **weights)
    (folder / "config.json").write_text(json.dumps(vars(model.config)))


def prepare(text_file: Path, folder: Path, vocab: int) -> tuple[Tokenizer, Tokens]:
    """Learn the tokenizer and turn the text into numbers. Kept, because it takes minutes."""
    folder.mkdir(parents=True, exist_ok=True)
    words, numbers = folder / "tokenizer.json", folder / "tokens.npy"
    if words.exists() and numbers.exists():
        return Tokenizer.load(words), np.load(numbers)
    text = text_file.read_text()
    tokenizer = Tokenizer.train(text[:5_000_000], vocab)
    tokens = np.array(tokenizer.encode(text), dtype=np.uint16)
    tokenizer.save(words)
    np.save(numbers, tokens)
    return tokenizer, tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--vocab", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=32)
    options = parser.parse_args()
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    _, tokens = prepare(options.text, options.out, options.vocab)
    cut = int(len(tokens) * 0.95)
    learn, held = tokens[:cut], tokens[cut:]  # the last part is never trained on
    vocab = max(options.vocab, int(tokens.max()) + 1)
    model = GPT(Config(vocab)).to(device)
    count = sum(p.numel() for p in model.parameters())
    print(f"{len(learn):,} tokens to learn from, {len(held):,} held out, {count:,} weights")
    simple = Bigram(learn, vocab).loss(held)
    print(f"bigram baseline, held out: {simple:.3f}", flush=True)
    started, history = time.time(), []

    def show(step: int, value: float) -> None:
        if step % 500 and step != options.steps - 1:
            return
        real = measure(model, held)
        history.append({"step": step, "train": value, "held": real})
        spent = time.time() - started
        print(f"step {step}: train {value:.3f}, held out {real:.3f}, {spent:.0f} s", flush=True)

    train(model, batches(learn, options.batch, model.config.context, 0), options.steps, show=show)
    save(model, options.out)
    result = {"weights": count, "bigram": simple, "history": history, "steps": options.steps}
    result |= {"seconds": round(time.time() - started), "learn": len(learn), "held": len(held)}
    (options.out / "training.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
