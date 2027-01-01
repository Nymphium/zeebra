"""2連単の市場の確率で2連複と複勝を選ぶ実験の、確率・買い目・精算・日の分け方を人工データで確かめる。"""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cross_place import kind_odds, place_probs, split_periods, stats
from zeebra.tickets import TICKETS


def exacta(top=2.0, rest=58.0):
    """1-2 が取り分 0.5、残りの29組が 1/58 ずつになる2連単のオッズ。"""
    return {"2連単": {f"{i}-{j}": top if (i, j) == (1, 2) else rest for i, j in TICKETS["2連単"]}}


def test_2連複と複勝の確率は2連単の取り分の和になる():
    probs = place_probs(exacta())
    pairs = dict(zip(TICKETS["2連複"], probs["2連複"]))
    assert pairs[1, 2] == pytest.approx(0.5 + 1 / 58)
    assert pairs[3, 4] == pytest.approx(2 / 58)
    assert probs["2連複"].sum() == pytest.approx(1)
    assert probs["複勝"] == pytest.approx([0.5 + 9 / 58] * 2 + [10 / 58] * 4)
    assert probs["複勝"].sum() == pytest.approx(2)


def test_2連単の組がそろわなければ確率は作らない():
    odds = exacta()
    odds["2連単"]["6-5"] = 0.0
    assert place_probs(odds) is None


def test_複勝は下限のオッズで選び_下限が0の艇は選ばない():
    odds = {"複勝": {"1": [1.5, 9.0], "2": [0.0, 9.0]}}
    assert list(kind_odds(odds, "複勝")) == [1.5, 0, 0, 0, 0, 0]


def test_複勝は2着までの艇が当たり_返還艇は購入額が戻る():
    race = SimpleNamespace(day="261201", venue=1, no=1, void=frozenset({6}), payouts={"複勝": {(1,): 130, (2,): 250}})
    probs = np.array([0.6, 0.6, 0.5, 0.0, 0.0, 0.5])
    odds = np.array([2.0, 2.0, 1.5, 2.0, 2.0, 3.0])  # 3号艇は期待値 0.75 で買わない
    at = {"複勝": (probs, odds)}
    r = stats([(race, at, at)], "複勝", (0.2, 1.0))
    assert (r["bets"], r["hits"], r["cost"], r["back"]) == (3, 2, 300, 130 + 250 + 100)
    assert r["calibration"] == pytest.approx(2 / 1.2)  # 返還の6号艇は確率の合計に入れない


def test_splitより前は評価_以降は締切前のオッズがある日だけを締切前の期間にする():
    days = ["261216", "261231", "261201", "261230", "261215"]
    assert split_periods(days, "261216", {"261230", "261231", "261201"}) == (
        ["261201", "261215"],
        ["261216"],
        ["261230", "261231"],
    )
