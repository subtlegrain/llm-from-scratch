# `train.py`

Code: [`src/llm_from_scratch/train.py`](../src/llm_from_scratch/train.py). Tests: [`tests/test_model.py`](../tests/test_model.py).

Teaches the model: guess the next token, see how wrong it was, change every weight a little.

## Read it in this order

1. `batches` cuts random pieces out of the text. The right answer for each token is the one after it, so nobody has to label anything.
2. `train` is the loop. `backward` works out how each weight should change, and the optimizer changes it.
3. `measure` asks how good the model is on text it never saw.
4. `prepare` and `save` keep everything on disk.

## Choices worth knowing

- **It has to learn one batch by heart first.** That is the best test for a training loop. If it cannot memorise four short texts, something is broken, and a long run would only hide it.
- **The last 5% of the text is held out.** The loss on the training text always looks good. Only text it has not seen shows whether it learned the language.
- **The learning rate rises and then falls.** The first steps are wild because nothing is known yet. The last ones are small, to settle.
- **Changes are capped.** One strange batch cannot throw away an hour of work.

## Known limits

- It cannot continue a run that was stopped.
- The text has to fit in memory.

## Check yourself

1. Why is the held-out text the end of the file and not random lines?
2. The training loss falls and the held-out loss rises. What is happening?
