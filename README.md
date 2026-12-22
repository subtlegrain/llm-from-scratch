# LLM from scratch

A small language model from the first step to the last: a tokenizer, a transformer trained in PyTorch, and an engine that runs it with nothing but NumPy. Every file has a page that explains it.

```
text -> tokens -> numbers -> 6 layers, each piece looks at the ones before it -> a score for every next token -> choose one -> again
```

**[Try the model in your browser](https://www.sudipkhatri1.com.np/work/llm-from-scratch).** It runs on your own device.

## What I measured

- **It learned.** Loss 1.84 on stories it never saw. Counting word pairs gives 3.46. 5.3 million weights, 29 minutes on a laptop with 8 GB.
- **It is GPT-2's design.** With OpenAI's real weights, the scores differ by at most 0.000153 from the well-known version.
- **The cache makes writing 2.7 times faster** at 248 tokens, and changes nothing in the text.
- **8-bit weights need 3.9 times less memory,** and the loss changes by less than 0.001.
- **Four requests at once** give 1.9 times as many tokens a second as one at a time. Sixteen give no more than four: this laptop is busy by then.

[All numbers, and a story it wrote](docs/benchmarks.md)

## Where it stands

Every step of the first plan is built and tested.

- [x] **Tokenizer.** Any text, Nepali included, survives a round trip.
- [x] **Transformer in PyTorch.** Given the same weights, its scores match GPT-2 to 4 decimals.
- [x] **Training loop.** It learns one batch by heart, and a real run beats the bigram baseline on held-out text.
- [x] **Inference with NumPy only.** The same weights give the same tokens as the PyTorch model.
- [x] **KV cache.** The same text with and without it, and a [chart](docs/engine.md) of the speed.
- [x] **Sampling.** Temperature, top-k and top-p, each tested against chances worked out by hand.
- [x] **8-bit weights.** Memory, speed and loss, before and after.
- [x] **Many requests at once.** The answers are the same as one at a time.

## Try it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

To train your own, follow [these four commands](docs/benchmarks.md#run-them-yourself). Then:

```python
from pathlib import Path
from llm_from_scratch.engine import Engine
from llm_from_scratch.tokenizer import Tokenizer

folder = Path("data/stories")
engine, words = Engine.load(folder), Tokenizer.load(folder / "tokenizer.json")
start = words.encode("Once upon a time, a little fox")
print(words.decode(start + engine.generate(start, 150, temperature=0.7, top_p=0.95)))
```

## Read the code

Each code file has a page that explains what it does, in what order to read it, why it is built that way and where it falls short. A test fails if a page is missing.

| File | Explained in |
|---|---|
| `tokenizer.py`, text to numbers and back | [docs/tokenizer.md](docs/tokenizer.md) |
| `model.py`, the transformer | [docs/model.md](docs/model.md) |
| `bigram.py`, the simple model to beat | [docs/bigram.md](docs/bigram.md) |
| `train.py`, how it learns | [docs/train.md](docs/train.md) |
| `engine.py`, runs it with NumPy, with a cache | [docs/engine.md](docs/engine.md) |
| `sample.py`, chooses the next token | [docs/sample.md](docs/sample.md) |
| `quant.py`, 8-bit weights | [docs/quant.md](docs/quant.md) |
| `batch.py`, many requests at once | [docs/batch.md](docs/batch.md) |

## Limits

- It only knows short stories for children, in English. It cannot answer questions.
- It sees at most 256 tokens, and it is about 30,000 times smaller than GPT-3.
- The aim is to understand every step, not to compete with a real model.
