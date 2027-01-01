"""2着の実験の確率が、条件付き確率として正しく、S0 が今のモデルと一致するかを確かめる。"""

from math import log

import numpy as np
import pytest

from experiments.second_place import conditional, fit_second, market_loss, pair_probs
from zeebra.model import _fit_stage
from zeebra.tickets import TICKETS, order_probs, ticket_probs


def artificial(n=400, seed=0):
    rng = np.random.default_rng(seed)
    win = rng.dirichlet([6, 3, 3, 2, 2, 1], n)
    order = np.array([rng.choice(6, 2, replace=False, p=p) for p in win])
    return win, rng.normal(size=(n, 6, 3)), order[:, 0], order[:, 1]


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_1着の艇の確率は0で残り5艇の合計は1(stage):
    win, x, first, second = artificial()
    p = conditional(fit_second(stage, win, x, first, second, 1.0), stage, win, x)
    assert p.shape == (len(win), 6, 6)
    assert not p[:, np.arange(6), np.arange(6)].any()
    assert np.allclose(p.sum(2), 1)


def test_S0は今のモデルと同じ2連単の確率になる():
    win, x, first, second = artificial()
    exacta = pair_probs(win, conditional(fit_second(0, win, x, first, second, 1.0), 0, win, x))["2連単"]
    power, lane = _fit_stage(win, second, (first,))
    expected = ticket_probs(order_probs(win, power, 1.0, lane), "2連単")
    assert np.abs(exacta - expected).max() < 1e-6


def test_2連複の確率は2連単の2通りの和():
    win, x, first, second = artificial()
    probs = pair_probs(win, conditional(fit_second(1, win, x, first, second, 1.0), 1, win, x))
    exacta = dict(zip(TICKETS["2連単"], probs["2連単"].T))
    for (a, b), quinella in zip(TICKETS["2連複"], probs["2連複"].T):
        assert np.allclose(quinella, exacta[a, b] + exacta[b, a])


def test_市場の対数損失は払戻と定数から求め確率は1を超えない():
    assert market_loss(280, 1.344) == pytest.approx(-log(100 / 280 / 1.344))
    assert market_loss(100, 0.9) == 0
