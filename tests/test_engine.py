"""The NumPy engine against PyTorch, the cache, 8-bit weights, sampling and batches."""

from pathlib import Path

import numpy as np
import pytest
import torch

from llm_from_scratch.batch import Request, serve
from llm_from_scratch.engine import Engine
from llm_from_scratch.model import GPT, Config
from llm_from_scratch.quant import Small, shrink, size
from llm_from_scratch.sample import chances, draw
from llm_from_scratch.train import save

CONFIG = Config(vocab=60, context=40, width=48, heads=6, layers=3)


@pytest.fixture(scope="module")
def model() -> GPT:
    torch.manual_seed(1)
    m = GPT(CONFIG)
    with torch.no_grad():  # larger weights than a fresh model has, so that differences show
        for p in m.parameters():
            p.mul_(4 if p.dim() == 2 else 1)
    return m.eval()


@pytest.fixture(scope="module")
def engine(model: GPT, tmp_path_factory: pytest.TempPathFactory) -> Engine:
    folder: Path = tmp_path_factory.mktemp("model")
    save(model, folder)
    return Engine.load(folder)


def test_same_scores_as_pytorch(model: GPT, engine: Engine) -> None:
    tokens = np.random.default_rng(0).integers(0, 60, (3, 40))
    with torch.no_grad():
        theirs = model(torch.from_numpy(tokens)).numpy()
    np.testing.assert_allclose(engine.forward(tokens), theirs, atol=1e-4)


def test_same_text_as_pytorch(model: GPT, engine: Engine) -> None:
    tokens = [5, 9, 2]
    for _ in range(30):
        with torch.no_grad():
            tokens.append(int(model(torch.tensor([tokens]))[0, -1].argmax()))
    assert engine.generate([5, 9, 2], 30) == tokens[3:]


def test_cache_changes_nothing(engine: Engine) -> None:
    text = np.random.default_rng(2).integers(0, 60, (1, 20))
    whole, cache = engine.forward(text), engine.new_cache()
    parts = [engine.forward(text[:, a:b], cache) for a, b in ((0, 7), (7, 8), (8, 20))]
    np.testing.assert_allclose(np.concatenate(parts, axis=1), whole, atol=1e-4)
    slow = engine.generate([1, 2], 25, temperature=0.8, seed=3, use_cache=False)
    assert engine.generate([1, 2], 25, temperature=0.8, seed=3) == slow


def test_stops_when_full(engine: Engine) -> None:
    assert len(engine.generate([1] * 35, 100)) == 5
    with pytest.raises(ValueError, match="at most 40"):
        engine.forward(np.zeros((1, 41), dtype=int))
    with pytest.raises(ValueError, match="at least one"):
        engine.generate([], 3)


@pytest.mark.parametrize("places", [1, 3, 8])
def test_a_batch_gives_the_same_answers(engine: Engine, places: int) -> None:
    rng = np.random.default_rng(4)
    requests = [
        Request(
            rng.integers(0, 60, rng.integers(1, 12)).tolist(),
            int(rng.integers(1, 25)),
            temperature=0.7 * (i % 2),
            seed=i,
        )
        for i in range(9)
    ]
    serve(engine, requests, places)
    for r in requests:
        alone = engine.generate(r.prompt, r.count, temperature=r.temperature, seed=r.seed)
        assert r.out == alone


def test_a_batch_runs_the_model_less_often(engine: Engine) -> None:
    def ask() -> list[Request]:
        return [Request([i + 1], 10) for i in range(8)]

    assert serve(engine, ask(), 1) == 80
    assert serve(engine, ask(), 8) == 8 + 9


def test_stop_token_and_bad_requests(engine: Engine) -> None:
    first = engine.generate([3], 6)
    r = Request([3], 6, stop=first[2])
    serve(engine, [r], 2)
    assert r.out == first[: first.index(first[2]) + 1]
    for bad in (Request([], 5), Request([1] * 40, 5), Request([1], 0)):
        with pytest.raises(ValueError):
            serve(engine, [bad], 1)


def test_eight_bits() -> None:
    w = np.random.default_rng(0).normal(size=(30, 200)).astype(np.float32)
    w[3] *= 1000  # one row with large weights must not spoil the others
    w[4] = 0
    small = Small.of(w)
    assert np.all(np.abs(small.back() - w) <= small.scale / 2 * 1.001)
    np.testing.assert_array_equal(small.rows(np.array([2, 5])), small.back()[[2, 5]])
    assert small.nbytes < w.nbytes / 3.8


def test_the_small_model_says_nearly_the_same(engine: Engine) -> None:
    weights = {k: engine._table(k) for k in engine.w}
    small = Engine(shrink(weights), engine.heads)
    text = np.random.default_rng(5).integers(0, 60, (2, 30))
    a, b = chances(engine.forward(text)), chances(small.forward(text))
    assert size(small.w) < size(weights) / 3 and 0 < np.abs(a - b).max() < 0.05


def test_temperature() -> None:
    scores = np.log(np.array([0.1, 0.2, 0.7]))
    np.testing.assert_allclose(chances(scores), [0.1, 0.2, 0.7])
    np.testing.assert_allclose(chances(scores, 0.5), np.array([1, 4, 49]) / 54)
    np.testing.assert_array_equal(chances(scores, 0), [0, 0, 1])
    assert chances(np.array([1e5, -1e5, 0.0]), 0.01).sum() == pytest.approx(1)


def test_top_k_and_top_p() -> None:
    scores = np.log(np.array([0.1, 0.5, 0.15, 0.25]))
    np.testing.assert_allclose(chances(scores, top_k=2), [0, 2 / 3, 0, 1 / 3])
    np.testing.assert_allclose(chances(scores, top_p=0.7), [0, 2 / 3, 0, 1 / 3])
    np.testing.assert_allclose(chances(scores, top_p=0.01), [0, 1, 0, 0])
    np.testing.assert_allclose(chances(scores, top_p=1), [0.1, 0.5, 0.15, 0.25])
    np.testing.assert_allclose(chances(scores, top_k=2, top_p=0.6), [0, 1, 0, 0])
    many = chances(np.stack([scores, scores[::-1]]), top_k=1)
    np.testing.assert_array_equal(many, [[0, 1, 0, 0], [0, 0, 1, 0]])


@pytest.mark.parametrize("wrong", [{"temperature": -1}, {"top_k": 0}, {"top_p": 0}, {"top_p": 2}])
def test_settings_that_make_no_sense(wrong: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        chances(np.zeros(3), **wrong)  # type: ignore[arg-type]


def test_draw_follows_the_chances() -> None:
    p = np.tile([0.2, 0.0, 0.5, 0.3], (40_000, 1))
    seen = np.bincount(draw(p, np.random.default_rng(0)), minlength=4) / 40_000
    np.testing.assert_allclose(seen, [0.2, 0, 0.5, 0.3], atol=0.01)
    assert seen[1] == 0
