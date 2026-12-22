# `quant.py`

Code: [`src/llm_from_scratch/quant.py`](../src/llm_from_scratch/quant.py). Tests: [`tests/test_engine.py`](../tests/test_engine.py).

Stores each weight in 8 bits instead of 32.

A weight such as 0.0371 becomes a whole number from -127 to 127. For each row, one scale says how much a step is worth.

## Choices worth knowing

- **One scale for each row.** With a single scale for a whole table, one large weight would push all the small ones to zero.
- **Only the big tables.** Biases and norms are less than 1% of the weights, and the model is sensitive to them.
- **The error has a limit.** It is never more than half a step, and a test checks that.

## Known limits

- **It is slower here, not faster.** NumPy has no fast multiplication for 8-bit numbers, so each table is turned back into 32 bits when it is used. Real engines multiply the small numbers directly. What this shows is the memory and the quality. [The numbers](benchmarks.md)

## Check yourself

1. Why do we lose so little, although every weight has changed?
2. What would 4 bits change in `Small.of`?
