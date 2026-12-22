"""The PyTorch model against GPT-2, and the training loop."""

from itertools import repeat

import numpy as np
import pytest
import torch

from llm_from_scratch.bigram import Bigram
from llm_from_scratch.model import GPT, Config, from_gpt2, loss
from llm_from_scratch.train import batches, measure, rate, train

TINY = Config(vocab=50, context=16, width=32, heads=4, layers=2)


def test_same_scores_as_gpt2() -> None:
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    c = GPT2Config(vocab_size=90, n_positions=24, n_embd=48, n_layer=3, n_head=4)
    theirs = GPT2LMHeadModel(c)
    theirs.train(False)
    ours = from_gpt2(theirs.state_dict(), heads=4)
    tokens = torch.randint(0, 90, (2, 24))
    with torch.no_grad():
        assert torch.allclose(ours(tokens), theirs(tokens).logits, atol=1e-4)


def test_the_future_is_hidden() -> None:
    torch.manual_seed(0)
    model, a = GPT(TINY), torch.randint(0, 50, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 50
    before, after = model(a), model(b)
    assert torch.allclose(before[0, :10], after[0, :10], atol=1e-6)
    assert not torch.allclose(before[0, 10:], after[0, 10:], atol=1e-3)


def test_too_long() -> None:
    with pytest.raises(ValueError, match="at most 16"):
        GPT(TINY)(torch.zeros(1, 17, dtype=torch.long))


def test_starts_by_knowing_nothing() -> None:
    torch.manual_seed(0)
    x = torch.randint(0, 50, (8, 16))
    assert abs(loss(GPT(TINY)(x), x.roll(-1, 1)).item() - np.log(50)) < 0.15


def test_learns_one_batch_by_heart() -> None:
    torch.manual_seed(0)
    x = torch.randint(0, 50, (4, 17))
    assert train(GPT(TINY), repeat((x[:, :-1], x[:, 1:])), steps=300, highest=3e-3) < 0.05


def test_beats_the_bigram_when_more_context_helps() -> None:
    # After 7 comes 1 or 2, depending on the token before the 7. A bigram cannot know which.
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tokens = np.concatenate([[a, 7, 1 if a == 3 else 2] for a in rng.choice([3, 4], 1500)])
    learn, held = tokens[:4000], tokens[4000:]
    model = GPT(Config(vocab=8, context=12, width=32, heads=4, layers=2))
    train(model, batches(learn, 16, 12, 0), steps=200, highest=3e-3)
    simple = Bigram(learn, 8).loss(held)
    assert measure(model, held) < simple - 0.15


def test_batches_are_the_next_token() -> None:
    x, y = next(batches(np.arange(100), 5, 8, 0))
    assert x.shape == (5, 8) and torch.equal(y, x + 1)


def test_rate_rises_and_falls() -> None:
    rates = [rate(s, 1000, 1.0) for s in range(1000)]
    assert rates[0] < 0.02 and max(rates) == pytest.approx(1.0) and rates[-1] < 0.11
    assert rates.index(max(rates)) in (99, 100)


def test_bigram_by_hand() -> None:
    model = Bigram(np.array([0, 1, 0, 1, 0, 2]), vocab=3, extra=0)
    # After a 0 comes 1 two times out of three. After a 1 always comes 0.
    assert model.loss(np.array([0, 1, 0])) == pytest.approx(-np.log(2 / 3) / 2)
