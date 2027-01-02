"""券種 × 確率の区間の地図の、区間・最良の組・元返し・通知の買い目の期待値を人工データで確かめる。"""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.kind_map import EDGES, band_ids, best_band, buy, final_ev, kind_data
from zeebra.tickets import TICKETS


@pytest.mark.parametrize("kind", EDGES)
def test_境の値ちょうどは上の区間に入る(kind):
    edges = np.array(EDGES[kind])
    assert band_ids(kind, edges).tolist() == [1, 2, 3, 4, 5, 6]
    assert band_ids(kind, edges - 1e-9).tolist() == [0, 1, 2, 3, 4, 5]


def test_券種ごとに境が違う():
    assert len(set(EDGES.values())) == 4


def test_買い目が200未満の区間は選ばず_回収率がちょうど100パーセントなら買う():
    results = {0: {"bets": 199, "roi": 2.0}, 1: {"bets": 200, "roi": 1.0}, 2: {"bets": 500, "roi": 0.9}}
    assert best_band(results) == (1, True)
    assert best_band({2: results[2]}) == (2, False)
    assert best_band({0: results[0]}) == (None, False)


def test_オッズ1倍が当たると払戻は購入額と同じ():
    race = SimpleNamespace(void=frozenset(), payouts={"複勝": {(1,): 100, (2,): 130}})
    mask = np.array([True, False, False, False, False, False])
    assert buy(race, "複勝", mask) == (1, 1, 100, 100)


def test_通知の買い目の確定で見た期待値():
    weights = np.arange(1.0, 31.0)
    s = weights / weights.sum()
    rate = 0.75
    odds = {"2連単": {f"{i}-{j}": rate / p for (i, j), p in zip(TICKETS["2連単"], s)}, "2連複": {"1-2": 3.0}}
    data = kind_data(odds)
    pair = sum(p for t, p in zip(TICKETS["2連単"], s) if set(t) == {1, 2})
    assert final_ev(data, {"kind": "2連複", "ticket": "1-2"}) == pytest.approx((pair * 3.0, 3.0))
    assert final_ev(data, {"kind": "2連単", "ticket": "3-4"})[0] == pytest.approx(rate)
    assert final_ev(data, {"kind": "2連複", "ticket": "1-3"}) is None
    assert final_ev(None, {"kind": "2連単", "ticket": "3-4"}) is None
