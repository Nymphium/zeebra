"""確定オッズでルールを選ぶ実験の、確率・買い目・精算・選び方を人工データで確かめる。"""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.final_rules import (
    ODDS_BANDS,
    band,
    choose_rule,
    choose_weight,
    exacta_win,
    lead_rows,
    lead_stats,
    market_probs,
    mix,
    overlap,
    settle,
    split_days,
    split_picks,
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


def row(captured, odds="x", day="20261230"):
    return {"day": day, "venue": 1, "no": 2, "captured_at": f"2026-12-30T{captured}+09:00", "odds": odds}


def test_締切の狙いの分数の前後2分に取れた行だけを使い_後の行を採る():
    finals = {("261230", 1, 2): row("12:10:00") | {"page_deadline": "12:00"}}
    key = ("261230", 1, 2)
    assert lead_rows([row("11:52:00"), row("11:58:00")], finals, 5) == {}
    picked = lead_rows([row("11:54:00", "先"), row("11:56:00", "後"), row("11:58:00")], finals, 5)
    assert picked[key]["odds"] == "後"
    assert lead_rows([row("11:55:00", day="20261231")], finals, 5) == {}


def test_選ぶのはその時点のオッズで精算は払戻():
    race = SimpleNamespace(day="261230", venue=1, no=2, void=frozenset(), payouts={"単勝": {(1,): 210}})
    probs = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    at, final = np.full(6, 1.0), np.full(6, 1.0)
    at[0], final[0] = 3.0, 2.1  # 期待値は時点で1.5、確定で1.05
    r = lead_stats([(race, probs, at, final)], 0.2, 1.3)
    assert (r["bets"], r["hits"], r["cost"], r["back"]) == (1, 1, 100, 210)
    assert r["ratio"] == pytest.approx(0.7)
    assert (r["ev_at"], r["ev_final"]) == pytest.approx((1.5, 1.05))
    assert r["picks"] == {("261230", 1, 2, 0)}


def test_重なりは同じレースの同じ艇の数():
    a = {("261230", 1, 1, 0), ("261230", 1, 1, 1), ("261230", 1, 2, 0)}
    b = {("261230", 1, 1, 0), ("261230", 1, 2, 1), ("261230", 2, 2, 0)}
    assert overlap(a, b) == 1


def test_2連単のオッズから逆算した1着の確率は合計1で_安い艇の確率が上がる():
    base = exacta_win(odds_of([20.0] * 30, "2連単"))
    cheap = exacta_win(odds_of([10.0 if t[0] == 1 else 20.0 for t in TICKETS["2連単"]], "2連単"))
    assert base.sum() == pytest.approx(1)
    assert cheap.sum() == pytest.approx(1)
    assert cheap[0] > base[0]
    assert (cheap[1:] < base[1:]).all()


def test_2連単の組が欠けるか0のオッズがあれば1着の確率は作らない():
    assert exacta_win(odds_of([20.0] * 29, "2連単")) is None
    assert exacta_win(odds_of([20.0] * 29 + [0.0], "2連単")) is None


def test_2着が残りから等確率なら_逆算で元の1着の確率に戻る():
    p = np.array([0.4, 0.2, 0.15, 0.1, 0.1, 0.05])
    odds = odds_of([0.75 / (p[i - 1] / 5) for i, _ in TICKETS["2連単"]], "2連単")
    assert np.allclose(exacta_win(odds), p)


def test_買い目を両方と片方だけに分ける():
    a = {("261230", 1, 1, 0), ("261230", 1, 2, 0)}
    b = {("261230", 1, 1, 0), ("261230", 1, 3, 0)}
    assert split_picks(a, b) == ({("261230", 1, 1, 0)}, {("261230", 1, 2, 0)}, {("261230", 1, 3, 0)})
