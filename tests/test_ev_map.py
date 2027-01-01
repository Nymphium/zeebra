"""艇番 × q の区間の期待値の地図の、較正・組分け・選び方・精算を人工データで確かめる。"""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.ev_map import BOATS_MIN, calibrate, choose_groups, fit_calibration, group_ids, settle_boats

A = np.array([0.0, -0.2, 0.1, 0.3, -0.1, 0.2])
B = np.array([1.2, 0.9, 1.1, 0.8, 1.0, 1.3])


@pytest.mark.parametrize(("a", "b"), [(A, B), (np.zeros(6), np.ones(6))])
def test_較正は1着を引いた係数を取り戻す(a, b):
    rng = np.random.default_rng(0)
    q = rng.dirichlet(np.ones(6), 400000)
    p = calibrate(q, a, b)
    hit = (p.cumsum(1) < rng.random((len(q), 1))).sum(1)
    got_a, got_b = fit_calibration(q, hit)
    assert got_a == pytest.approx(a, abs=0.05)
    assert got_b == pytest.approx(b, abs=0.05)


def test_収束しなければ例外():
    q = np.random.default_rng(0).dirichlet(np.ones(6), 100)
    with pytest.raises(RuntimeError):
        fit_calibration(q, np.arange(100) % 6, max_steps=1)


def test_境の値ちょうどは上の区間に入る():
    q = np.array([[0.0499, 0.05, 0.1, 0.5, 0.7, 1.0]])
    assert group_ids(q).tolist() == [[0, 7 + 1, 14 + 2, 21 + 5, 28 + 6, 35 + 6]]


def test_艇数が足りない組と平均がちょうど境の組は選ばない():
    gid = np.repeat([1, 2, 3], [BOATS_MIN - 1, BOATS_MIN, BOATS_MIN])
    value = np.repeat([2.0, 1.05, 1.06], [BOATS_MIN - 1, BOATS_MIN, BOATS_MIN])
    assert choose_groups(gid, value) == [3]


def test_返還艇の買い目は購入額が戻り的中に数えない():
    race = SimpleNamespace(void=frozenset({2}), payouts={"単勝": {(1,): 300}})
    mask = np.array([True, True, False, False, False, False])
    assert settle_boats(race, mask) == (2, 1, 200, 400)
