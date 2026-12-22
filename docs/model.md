# `model.py`

Code: [`src/llm_from_scratch/model.py`](../src/llm_from_scratch/model.py). Tests: [`tests/test_model.py`](../tests/test_model.py).

The transformer: it reads tokens and gives every possible next token a score.

## Read it in this order

1. `GPT.forward` is the whole story in six lines. Each token becomes a list of numbers. Its place in the text is added. The blocks work on it, and the result is compared with every token in the vocabulary.
2. `Block` does two things: look around, then think. Each result is added to what was there before, so nothing is lost on the way.
3. `Attention` is the looking around. Every token asks a question (`q`), offers a label (`k`) and carries a message (`v`). A question that fits a label gets more of its message.
4. `from_gpt2` renames OpenAI's weights so that they fit here.

## Choices worth knowing

- **The future is hidden.** Without the triangle in `past`, the model could read the answer it should guess. Training would look perfect and the model would be useless.
- **It is checked against GPT-2.** The same weights go into this model and into the one from the `transformers` library. All scores agree to four decimals. A small mistake in a transformer rarely crashes. It only makes the model a bit worse, so without a reference you would not notice.
- **One table reads and writes.** The table that turns tokens into numbers also turns numbers back into tokens.
- **The last layers of each block start smaller.** There are two for each block, and their results are added up. Without this, the sum would grow with the number of blocks.

## Known limits

- The attention is written out so that it can be read. PyTorch has a faster built-in version.
- The place of a token is learned for 256 positions. A longer text needs a new model.

## Check yourself

1. Why divide the scores in `Attention` by a square root?
2. What would the training loss look like if the future were not hidden?
