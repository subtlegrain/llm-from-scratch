# `sample.py`

Code: [`src/llm_from_scratch/sample.py`](../src/llm_from_scratch/sample.py). Tests: [`tests/test_engine.py`](../tests/test_engine.py).

Chooses the next token. The model gives scores; this file decides what to do with them.

## The three settings

| Setting | What it does |
|---|---|
| Temperature | Below 1 the favourites win more often, above 1 the others get a chance. At 0 the best one always wins |
| Top-k | Only the k best tokens stay |
| Top-p | The best tokens stay until together they reach p. A sure model keeps few, an unsure one many |

## Choices worth knowing

- **They are tested with chances worked out by hand**, not by looking at the text. A mistake in sampling still gives text that looks fine.
- **Top-p comes after top-k** and works on what is left.
- **One token always stays**, however small top-p is.

## Check yourself

1. Why is top-p often a better choice than top-k?
2. What happens to the text at a temperature of 5?
