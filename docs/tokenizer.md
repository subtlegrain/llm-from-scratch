# `tokenizer.py`

Code: [`src/llm_from_scratch/tokenizer.py`](../src/llm_from_scratch/tokenizer.py). Tests: [`tests/test_tokenizer.py`](../tests/test_tokenizer.py).

A model only works with numbers. This file turns text into a list of numbers (tokens) and back.

## The idea

Text is already numbers: every character is stored as one or more bytes, each from 0 to 255. Using those directly works for any language, but the lists get long. So BPE looks for the pair that appears together most often, gives it a new number, and repeats. Common words end up as one token. Rare words stay in pieces.

## Read it in this order

1. `merge` replaces one pair everywhere in a list. Everything else is built on it.
2. `Tokenizer.train` counts pairs, merges the most common one, and repeats until the vocabulary is full.
3. `Tokenizer.__init__` rebuilds the bytes behind each token from the list of merges. The merges are the whole tokenizer, so they are all that `save` writes.
4. `_encode_chunk` applies the merges to new text in the order they were learned.
5. `decode` joins the bytes and reads them as text.

## Choices worth knowing

- **Text is split into chunks first.** Merges never cross from one word into the next, so "the cat" does not become one odd token.
- **Order matters when encoding.** Later merges are built from earlier ones. Applying them in the wrong order gives tokens the model never saw in training.
- **Ties are broken the same way every time.** Without that, training twice could give two different tokenizers and make saved models unreadable.

## Known limits

- Training recounts every pair after each merge. That is easy to read but slow on large text. Updating only the pairs that changed is the usual fix.
- `\w` in Python does not match Devanagari vowel signs, so Nepali words are split into more chunks than they should be. Nothing is lost, but Nepali needs more tokens than it should.

## Check yourself

1. Why start with 256 tokens and not with the alphabet?
2. What would go wrong if `encode` merged the most common pair in the new text instead of the earliest learned one?
3. Why can `decode` meet half a character, and what does it do then?
