"""買い目の選び方・配分・精算。口数の行列は レース×組 で、1口100円。"""

import numpy as np

from zeebra.tickets import TICKETS


def _ranks(p):
    return np.argsort(np.argsort(-p, axis=1, kind="stable"), axis=1)


def top(p, n):
    """確率の高い順に n 点。"""
    return (_ranks(p) < n).astype(int)


def cover(p, goal):
    """確率の高い順に、合計が goal に届くまで広げる。"""
    desc = np.sort(p, axis=1)[:, ::-1]
    n = (np.cumsum(desc, axis=1) < goal - 1e-9).sum(1) + 1
    return (_ranks(p) < n[:, None]).astype(int)


def weighted(p, chosen, units):
    """選んだ組へ units 口を確率に比例して配る。端数は大きい順に切り上げ、合計を units に合わせる。"""
    share = p * (chosen > 0)
    exact = units * share / share.sum(1, keepdims=True)
    base = np.floor(exact)
    return (base + (_ranks(exact - base) < (units - base.sum(1))[:, None])).astype(int)


def box(win, kind, n):
    """1着確率の上位 n 艇だけで作れる組をすべて。"""
    chosen = _ranks(win) < n
    return np.stack([chosen[:, [b - 1 for b in t]].all(1) for t in TICKETS[kind]], axis=1).astype(int)


def flow(win, kind, n):
    """本命を1着に固定し、続く n 艇を2着以下へ流す。"""
    rank = _ranks(win)
    return np.stack(
        [(rank[:, t[0] - 1] == 0) & (rank[:, [b - 1 for b in t[1:]]] <= n).all(1) for t in TICKETS[kind]], axis=1
    ).astype(int)


def settle(races, kind, stakes):
    """レースごとの購入額と戻り(円)。返還艇を含む組は全額が戻る。

    shortcut: 特払い(的中者なし)は払戻0とみなす。5,251レース中およそ20件。複勝を細かく比べるなら読み取りから対応する。
    """
    back = np.array(
        [[100 if r.void.intersection(t) else r.payouts.get(kind, {}).get(t, 0) for t in TICKETS[kind]] for r in races]
    )
    return stakes.sum(1) * 100, (stakes * back).sum(1)
