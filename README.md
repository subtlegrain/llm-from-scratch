# LLM from scratch

Train a small language model in PyTorch, then run it with an inference engine written by hand. Every file has a page that explains it.

## Where it stands

A ticked step is built and tested. The rest is the plan, with the test each step has to pass.

- [x] **Tokenizer.** Any text, Nepali included, survives a round trip.
- [ ] **Transformer in PyTorch.** Given the same weights, its outputs match a reference GPT-2 to 4 decimals.
- [ ] **Training loop.** It overfits one batch to near zero loss, then a real run beats a bigram baseline on held-out text.
- [ ] **Inference with NumPy only.** The same weights give the same tokens as the PyTorch model.
- [ ] **KV cache.** Same output with and without the cache, and a chart of the speed difference.
- [ ] **Sampling.** Temperature, top-k and top-p, each tested against its definition.
- [ ] **8-bit weights.** Memory, speed and loss measured before and after.
- [ ] **Batching many requests.** Tokens per second measured at 1, 4 and 16 requests at once.

## Try it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python
```

```python
from llm_from_scratch.tokenizer import Tokenizer

tok = Tokenizer.train("low lower lowest " * 100, vocab_size=270)
ids = tok.encode("lowest")
print(ids, tok.decode(ids))
```

## Read the code

Each code file has a page that explains what it does, in what order to read it, why it is built that way and where it falls short. A test fails if a page is missing.

| File | Explained in |
|---|---|
| `src/llm_from_scratch/tokenizer.py` | [docs/tokenizer.md](docs/tokenizer.md) |

## Limits

It is built on a MacBook with 8 GB of memory, so the models are small (millions of weights, not billions). The aim is to understand every step, not to compete with a real model.
