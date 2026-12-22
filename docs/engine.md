# `engine.py`

Code: [`src/llm_from_scratch/engine.py`](../src/llm_from_scratch/engine.py). Tests: [`tests/test_engine.py`](../tests/test_engine.py).

Runs the trained model with NumPy only. Every step from numbers to text is in this file.

## Read it in this order

1. `forward` is the same six lines as in `model.py`, without PyTorch.
2. `Cache` keeps what earlier tokens worked out.
3. `generate` writes: score, choose, add the token, repeat.

## The cache

To write token 100, the model needs the labels and messages of the 99 before it. They have not changed since they were made. Without a cache all of them are worked out again for every new token, so the work for each token grows with the text. With a cache only the new token goes through the model.

![Seconds with and without the cache](cache.svg)

The text is the same with and without it. [The numbers](benchmarks.md)

## Choices worth knowing

- **Texts of different lengths share one cache.** Each row knows its own length. `seen` says for every token which places it may look at, so leftovers from an older text are never used.
- **It is tested against PyTorch**, score by score and token by token.

## Known limits

- It runs on the CPU, in 32 bits, and stops at 256 tokens.
- The cache is as large as the longest text from the start, even for a short one.

## Check yourself

1. Why does the cache not have to be cleared when a new text takes a row?
2. What would you have to keep if the model could forget its oldest tokens?
