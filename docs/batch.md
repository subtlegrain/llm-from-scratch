# `batch.py`

Code: [`src/llm_from_scratch/batch.py`](../src/llm_from_scratch/batch.py). Tests: [`tests/test_engine.py`](../tests/test_engine.py).

Answers many requests at once.

A processor multiplies one large table almost as fast as a small one. So writing one token for 16 people takes far less than 16 times as long as for one.

## How it works

There are a fixed number of places. Each request takes one, and every run of the model adds one token to all of them. **A finished request leaves at once and the next one sits down**, while the others keep writing. If everybody waited for the longest answer, most places would soon be empty.

## Choices worth knowing

- **Prompts go in alone**, because they differ in length.
- **A request gets the same answer in a batch as alone**, also with random sampling. Each has its own random numbers, so a neighbour cannot change them. A test compares them.

## Known limits

- A long prompt makes everybody else wait while it goes in.
- All requests are known at the start. A real server would keep accepting new ones.

## Check yourself

1. Why does each request need its own random numbers?
2. Requests ask for 10 and 200 tokens. How much is saved by not waiting?
