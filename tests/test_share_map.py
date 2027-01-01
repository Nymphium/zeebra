"""2連単の確率から単勝の取り分への写し方を、人工データで確かめる。"""

import numpy as np

from experiments.final_odds import FLOOR
from experiments.share_map import apply_map, fit_map, split_periods

A = np.array([0.0, 0.3, -0.2, 0.1, -0.4, 0.2])
B = np.array([1.2, 0.9, 1.0, 0.8, 1.1, 0.7])


def races(n=500):
    return np.random.default_rng(0).dirichlet(np.full(6, 8.0), n)


def softmax(score):
    e = np.exp(score)
    return e / e.sum(1, keepdims=True)


def test_既知の係数で作った取り分から係数を取り戻す():
    q = races()
    a, b = fit_map(q, softmax(A + B * np.log(q)), by_lane=True)
    assert np.allclose(a, A, atol=1e-3)
    assert np.allclose(b, B, atol=1e-3)
    a, b = fit_map(q, softmax(1.3 * np.log(q)), by_lane=False)
    assert np.allclose(a, 0)
    assert np.allclose(b, 1.3, atol=1e-3)


def test_取り分がqと同じなら傾き1で切片0():
    q = races()
    a, b = fit_map(q, q, by_lane=True)
    assert np.allclose(a, 0, atol=1e-6)
    assert np.allclose(b, 1, atol=1e-6)


def test_写した取り分はレースごとに合計1で下限以上():
    q = np.array([[0.97, 0.02, 0.01, 0.0, 0.0, 0.0], [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]])
    p = apply_map(q, np.zeros(6), np.full(6, 2.0))
    assert np.allclose(p.sum(1), 1)
    assert (p >= FLOOR - 1e-12).all()


def test_日は評価_選ぶ_締切前の3つに重ならず分かれる():
    days = ["261214", "261215", "261216", "261229", "261230", "261231"]
    parts = split_periods(days, {"261230", "261231"}, "261216")
    assert parts == (["261214", "261215"], ["261216", "261229"], ["261230", "261231"])
