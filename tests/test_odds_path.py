"""オッズの推移から確定オッズを見積もる回帰が、先の記録と後の日を覗かないことを人工データで確かめる。"""

from math import log

import numpy as np
import pytest

from experiments.odds_path import NAMES, build, fit_ridge, metrics, predict_days
from zeebra.tickets import TICKETS

KEY = ("261230", 1, 5)


def row(scale=1.0):
    kinds = ("単勝", "2連単", "2連複")
    return {"odds": {k: {"-".join(map(str, t)): scale * (2.0 + n) for n, t in enumerate(TICKETS[k])} for k in kinds}}


def points(**changes):
    base = {"60分前": {KEY: row(1.5)}, "15分前": {KEY: row(1.2)}, "5分前": {KEY: row()}, "2分前": {KEY: row()}}
    return base | changes


@pytest.mark.parametrize("kind", ["単勝", "2連単", "2連複"])
def test_説明変数は2分前と確定の値によらない(kind):
    a = build(kind, {KEY: row(0.9)}, points())
    b = build(kind, {KEY: row(0.4)}, points(**{"2分前": {KEY: row(7.0)}}))
    assert np.array_equal(a["X"], b["X"], equal_nan=True)
    assert not np.array_equal(a["y"], b["y"])


def test_目的変数は確定と5分前の比の対数で_0の組は数えて外す():
    final = row(0.5)
    final["odds"]["単勝"]["1"] = 0.0
    d = build("単勝", {KEY: final}, points())
    assert d["y"] == pytest.approx([log(0.5)] * 5)
    assert d["excluded"]["確定が0か欠け"] == 1


def test_前の時点の記録がない組は変化が0で欠けの列が立つ():
    d = build("2連単", {KEY: row()}, points(**{"60分前": {}}))
    column = dict(zip(NAMES["2連単"], d["X"].T))
    assert not column["15分前÷60分前"].any()
    assert column["60分前なし"].all()
    assert column["5分前÷15分前"] == pytest.approx(log(1 / 1.2))
    assert not column["15分前なし"].any()


def linear(days=3, n=200):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(days * n, 2))
    day = np.repeat([f"2612{d:02}" for d in range(1, days + 1)], n)
    return x, 0.5 + x @ np.array([2.0, -1.0]), day


def test_リッジ回帰は作った線形の関係を取り戻す():
    x, y, _ = linear()
    assert fit_ridge(x, y, 1e-6)(x) == pytest.approx(y, abs=1e-6)


def test_ある日とそれより後の日は学習に使わない():
    x, y, day = linear()
    base = predict_days(x, y, day)
    shifted = predict_days(x, np.where(day >= "261202", y + 100, y), day)
    assert sorted(base) == ["261202", "261203"]
    assert np.array_equal(base["261202"], shifted["261202"])
    assert not np.allclose(base["261203"], shifted["261203"])


def test_2つの指標():
    final = np.array([10.0, 10.0, 10.0, 10.0])
    estimate = np.array([10.0, 11.9, 13.0, 5.0])
    within, median = metrics(estimate, final)
    assert within == 0.5
    assert median == pytest.approx((log(1.19) + log(1.3)) / 2)
