# `bigram.py`

Code: [`src/llm_from_scratch/bigram.py`](../src/llm_from_scratch/bigram.py). Tests: [`tests/test_model.py`](../tests/test_model.py).

The simplest language model there is: it counts which token follows which.

It is the bar that the transformer has to clear. A loss of 1.6 means nothing by itself. "1.6, where counting pairs gives 3.5" does.

## Choices worth knowing

- **A little is added to every pair.** A pair that never appeared would otherwise have a chance of zero, and one of those in the test text makes the loss infinite.
- **It is measured on the same held-out text** as the transformer, with the same formula.

## Check yourself

1. What can this model never learn, however much text it sees?
