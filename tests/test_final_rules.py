"""確定オッズでルールを選ぶ実験の、確率・買い目・精算・選び方を人工データで確かめる。"""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.final_rules import (
    ODDS_BANDS,
    band,
    choose_rule,
    choose_weight,
    market_probs,
    mix,
    settle,
    split_days,
)
from zeebra.tickets import TICKETS


def odds_of(values, kind="2連複"):
    return {kind: {"-".join(map(str, t)): v for t, v in zip(TICKETS[kind], values)}}


def test_市場の確率は合計1でオッズの逆数に比例する():
    values = np.arange(2.0, 17.0)
    q = market_probs(odds_of(values), "2連複")
    assert q.sum() == pytest.approx(1)
    assert np.allclose(q * values, q[0] * values[0])


def test_組が欠けるか0のオッズがあるレースは使わない():
    values = [5.0] * 15
    assert market_probs(odds_of(values[:-1]), "2連複") is None
    assert market_probs(odds_of([*values[:-1], 0.0]), "2連複") is None
    assert market_probs({}, "2連複") is None


def test_混合は重み0で市場_1でモデルになり合計は1():
    p, q = np.random.default_rng(0).dirichlet(np.ones(6), (2, 4))
    assert np.allclose(mix(p, q, 0), q)
    assert np.allclose(mix(p, q, 1), p)
    assert np.allclose(mix(p, q, 0.3).sum(1), 1)


@pytest.mark.parametrize(("model_is_right", "expected"), [(True, 1.0), (False, 0.0)])
def test_前半の対数損失が最小の重みを選ぶ(model_is_right, expected):
    rng = np.random.default_rng(0)
    truth = rng.dirichlet(np.ones(6), 4000)
    noise = rng.dirichlet(np.ones(6), 4000)
    hit = np.array([rng.choice(6, p=p) for p in truth])
    p, q = (truth, noise) if model_is_right else (noise, truth)
    assert choose_weight(p, q, hit) == expected


def race(payouts, void=()):
    return SimpleNamespace(void=frozenset(void), payouts={"2連単": payouts})


def test_確率が下限以上で期待値がしきい値を超える組だけを買う():
    probs = np.zeros(30)
    odds = np.full(30, 4.0)
    probs[:4] = 0.5, 0.25, 0.375, 0.2  # 期待値 2.0, 1.0(しきい値と同じ), 1.5, 0.8
    assert settle(race({}), "2連単", probs, odds, 0.0, 1.0)[0] == 2
    assert settle(race({}), "2連単", probs, odds, 0.5, 1.0)[0] == 1


def test_当たりは払戻_返還艇は100円戻り的中に数えず_外れは0():
    probs = np.zeros(30)
    probs[[0, 1, 29]] = 0.5  # 1-2, 1-3, 6-5
    odds = np.full(30, 4.0)
    assert settle(race({(1, 2): 730}), "2連単", probs, odds, 0.0, 1.0) == (3, 1, 300, 730)
    assert settle(race({(1, 2): 730}, void=[6]), "2連単", probs, odds, 0.0, 1.0) == (3, 1, 300, 830)


def summary(bets, roi, margin):
    return {"bets": bets, "roi": roi, "margin": margin}


def test_点数が足りる組のうち回収率から幅を引いた値が最大の組を選ぶ():
    results = {
        "少なすぎる": summary(99, 3.0, 0.0),
        "回収率は高いが幅が広い": summary(500, 1.4, 0.8),
        "選ばれる": summary(100, 0.9, 0.1),
    }
    assert choose_rule(results) == "選ばれる"
    assert choose_rule({"少なすぎる": summary(99, 3.0, 0.0)}) is None


@pytest.mark.parametrize(("n", "first"), [(16, 8), (15, 8)])
def test_前半と後半に分け_奇数なら前半が1日多い(n, first):
    days = [f"2612{d:02}" for d in range(n, 0, -1)]
    a, b = split_days(days)
    assert (len(a), len(b)) == (first, n - first)
    assert max(a) < min(b)


def test_帯の境目の値は上の帯に入る():
    labels = ODDS_BANDS[1]
    assert [labels[band(v)] for v in (1.9, 2.0, 5.0, 99.9, 100.0)] == ["<2", "2–5", "5–10", "50–100", "100+"]
