# Benchmarks

Measured on a MacBook with an Apple M1 and 8 GB of memory. Times are the middle of three runs. For the cache it is the fastest of several, because other programs can only slow a run down.

## Training

5,868,635 tokens of short stories to learn from, 308,876 held out, 5,328,896 weights, 3,000 steps, 29 minutes.

| Step | Loss on the training text | Loss on text it never saw |
|---|---|---|
| 0 | 7.68 | 7.63 |
| 500 | 2.61 | 2.76 |
| 1000 | 2.25 | 2.27 |
| 1500 | 1.94 | 2.07 |
| 2000 | 1.86 | 1.95 |
| 2500 | 1.64 | 1.87 |
| 2999 | 1.78 | 1.84 |

The [bigram baseline](bigram.md), which only counts pairs, reaches 3.46 on the same text. The loss was still falling at the end, so more steps would help.

The text comes from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories): stories for small children, written by GPT-4 with a small vocabulary. They let a tiny model learn to write whole sentences.

### What it writes

> Once upon a time, a little girl named Maya found a red kite. She liked the kite very much. She would play with it all day long.
> One day, Maya met a new friend. The new friend was a small bird who was sad. The bird could not fly like Maya. Maya was sad.
> Maya wanted to help the new bird. She asked her mom, "Why is my friend?" Her mom said, "The bird has a blue ball. It can't be sad. I have to give it to everyone." Maya was sad, but she wanted to help.
> Maya wanted to help the new friend. She looked all around her garden to find the blue ball. Mayaa was very happy. She took a deep breath and saw that the bird was gone. Mayaaa was so happy she found the blue bird. She was happy again.

Names, feelings and grammar mostly work. The plot does not. "Mayaaa" shows that it builds words from pieces.

## Is it really GPT-2's design?

The real GPT-2 weights from OpenAI (124 million) were loaded into this model. The largest difference in 854,369 scores was 0.000153. The NumPy engine then continued "Kathmandu is the capital of Nepal. The highest mountain in the world is" with ' the Himalayas, which is the highest mountain in the'

## The cache

| Tokens written | With | Without | Times faster |
|---|---|---|---|
| 16 | 0.06 s | 0.08 s | 1.4 |
| 32 | 0.24 s | 0.42 s | 1.7 |
| 64 | 0.32 s | 0.51 s | 1.6 |
| 128 | 0.55 s | 1.53 s | 2.8 |
| 248 | 1.10 s | 2.98 s | 2.7 |

The text was the same every time. The longer the text, the more the cache saves.

## 8-bit weights

| | Memory | Loss on held-out text | Tokens a second |
|---|---|---|---|
| 32 bits | 21.3 MB | 1.7945 | 204 |
| 8 bits | 5.5 MB | 1.7947 | 85 |

3.9 times less memory for almost no loss of quality. It is slower here because NumPy has to turn the weights back first. [Why](quant.md)

This loss is measured on fewer pieces of text than the one above, so the two are not the same number.

## Many requests at once

32 requests of 60 tokens each:

| At once | Tokens a second, all together |
|---|---|
| 1 | 230 |
| 4 | 431 |
| 16 | 437 |

Sixteen are hardly faster than four. By then the laptop's processor has all the work it can take.

## Run them yourself

```bash
mkdir -p data && curl -L -o data/stories.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
uv run python -m llm_from_scratch.train data/stories.txt --out data/stories    # about 29 minutes
uv run python benchmarks/speed.py data/stories cache    # then: eight, batch
uv run python benchmarks/gpt2.py
```

## How far to trust them

- One training run, one laptop, and other programs were open.
- The engine is written to be read. Real engines are far faster.
