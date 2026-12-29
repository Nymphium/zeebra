"""真の確率を決めて作った模擬レースで、学習が確率を復元できるかを確かめる。"""

import warnings
from dataclasses import replace

import numpy as np

from zeebra.model import fit
from zeebra.races import Race


def simulate(n, second, third, seed=0):
    """真の1着確率は、艇番の有利さ・勝率・展示タイムで決まる。"""
    rng = np.random.default_rng(seed)
    races, truth = [], []
    for i in range(n):
        rate, tenji = rng.normal(5, 1, 6), rng.normal(6.8, 0.05, 6)
        score = np.exp(np.array([1.5, 0.3, 0.2, 0, -0.3, -0.8]) + 0.5 * rate - 8 * tenji)
        p = score / score.sum()
        order = []
        for power in (1, second, third):
            q = p**power
            q[order] = 0
            order.append(int(rng.choice(6, p=q / q.sum())))
        racers = tuple((1, float(r), 30.0, 5.0, 30.0, 33.0, 33.0) for r in rate)
        venue = int(rng.integers(1, 25))
        races.append(
            Race(f"{i:06}", venue, 1, racers, tuple(tenji), 3, 3, tuple(b + 1 for b in order), frozenset(), {})
        )
        truth.append(p)
    return races, np.array(truth)


def test_真の1着確率を復元する():
    races, truth = simulate(6000, 1.0, 1.0)
    predicted = fit(races[:5000], l2=1.0).win(races[5000:])
    assert np.abs(predicted - truth[5000:]).mean() < 0.02


def test_2着と3着に強さがどれだけ効くかを復元する():
    races, _ = simulate(6000, 0.7, 0.3)
    model = fit(races, l2=1.0)
    assert abs(model.second - 0.7) < 0.1
    assert abs(model.third - 0.3) < 0.1


def test_予測はレースの結果を使わない():
    races, _ = simulate(300, 1.0, 1.0)
    model = fit(races[:200], l2=1.0)
    hidden = [replace(r, order=(6, 5, 4), payouts={"単勝": {(6,): 9999}}, void=frozenset({1})) for r in races[200:]]
    assert np.array_equal(model.win(races[200:]), model.win(hidden))


def test_展示タイムが欠けていても予測できる():
    races, _ = simulate(300, 1.0, 1.0)
    model = fit(races[:200], l2=1.0)
    p = model.win([replace(races[0], exhibition=(None, *races[0].exhibition[1:]))])
    assert np.isclose(p.sum(), 1)


def test_締切前モデルは学習でも予測でも展示タイムと風と波に左右されない():
    races, _ = simulate(300, 1.0, 1.0)
    other = [replace(r, exhibition=r.exhibition[::-1], wind=9, wave=9) for r in races]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 全艇の展示タイムが欠けても、警告の出る計算をしない
        p = fit(races[:200], l2=1.0, blind=True).win(races[200:])
        q = fit(other[:200], l2=1.0, blind=True).win(other[200:])
    assert np.array_equal(p, q)
    assert np.allclose(p.sum(1), 1)
    # 伏せないモデルは、同じ入れ替えで予測が変わる
    assert not np.allclose(fit(races[:200], l2=1.0).win(races[200:]), fit(other[:200], l2=1.0).win(other[200:]))
