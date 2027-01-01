"""締切前のオッズから確定オッズを見積もる実験を、人工データで確かめる。"""

from math import floor

import numpy as np
import pytest

from experiments.final_odds import (
    LAMBDAS,
    blend,
    blend_votes,
    buy_order,
    diluted,
    estimate_votes,
    fit,
    shares,
)


def odds_from(votes):
    total = sum(votes)
    return [max(1.0, floor(0.75 * total / n * 10) / 10) if n else 0.0 for n in votes]


@pytest.mark.parametrize("votes", [(50, 30, 10, 5, 4, 1), (60, 30, 10, 0, 0, 0), (95, 1, 1, 1, 1, 1)])
def test_逆算した票数はオッズを再現し_元の総票数を超えない(votes):
    total, counts = estimate_votes(odds_from(votes))
    assert total <= 100
    assert counts.sum() == total
    assert odds_from(counts.tolist()) == odds_from(votes)


def test_つじつまの合わないオッズは不明():
    assert estimate_votes([1.5] * 6) is None
    assert estimate_votes([0.0] * 6) is None


def test_票のない艇の取り分は0で合計は1():
    s = shares(np.array([2.0, 4.0, 0.0, 4.0, 0.0, 0.0]))
    assert s.tolist() == [0.5, 0.25, 0, 0.25, 0, 0]
    assert shares(np.zeros(6)) is None


def test_重み1つで寄せると_0で締切前_1で2連単の市場():
    s, q = np.random.default_rng(0).dirichlet(np.ones(6), (2, 3))
    assert np.allclose(blend(s, q, 0), s)
    assert np.allclose(blend(s, q, 1), q)


def test_票数が多いほど締切前の取り分に近く_Gが0なら締切前のまま():
    s = np.tile([0.5, 0.1, 0.1, 0.1, 0.1, 0.1], (2, 1))
    q = s[:, ::-1]
    p = blend_votes(s, q, np.array([1000.0, 10.0]), 100)
    assert abs(p[0] - s[0]).sum() < abs(p[1] - s[1]).sum()
    assert abs(p[1] - q[1]).sum() < abs(p[0] - q[0]).sum()
    assert np.allclose(blend_votes(s, q, np.array([1000.0, 10.0]), 0), s)


def test_誤差が最小の重みを選ぶ():
    s, q = np.random.default_rng(0).dirichlet(np.ones(6), (2, 200))
    data = {"s": s, "q": q, "f": 0.3 * s + 0.7 * q}
    assert fit(lambda d, lam: blend(d["s"], d["q"], lam), LAMBDAS, data) == pytest.approx(0.7)


def test_票のない艇は見積もりでは順番に入り_基準では入らない():
    q = np.array([[0.4, 0.3, 0.2, 0.06, 0.04, 0.0]])
    observed = np.array([[2.0, 3.0, 4.0, 0.0, 9.0, 0.0]])
    estimated = np.full((1, 6), 100.0)
    assert 3 in buy_order(q, estimated)
    assert 3 not in buy_order(q, observed)
    assert 4 not in buy_order(q, estimated)  # q が 0.05 未満


def test_自分の票を足したオッズ():
    assert diluted(100, 10, 1) == pytest.approx(0.75 * 101 / 11)
