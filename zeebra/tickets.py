"""1着確率から120通りの着順確率を作り、全券種の的中確率を同じ表から求める。"""

from itertools import combinations, permutations

import numpy as np

ORDERS = list(permutations(range(1, 7), 3))
_PAIRS, _BOATS = list(combinations(range(1, 7), 2)), [(b,) for b in range(1, 7)]
TICKETS = {
    "単勝": _BOATS,
    "複勝": _BOATS,
    "2連単": list(permutations(range(1, 7), 2)),
    "2連複": _PAIRS,
    "拡連複": _PAIRS,
    "3連単": ORDERS,
    "3連複": list(combinations(range(1, 7), 3)),
}
_WINS = {
    "単勝": lambda t, o: t[0] == o[0],
    "複勝": lambda t, o: t[0] in o[:2],
    "2連単": lambda t, o: t == o[:2],
    "2連複": lambda t, o: set(t) == set(o[:2]),
    "拡連複": lambda t, o: set(t) <= set(o),
    "3連単": lambda t, o: t == o,
    "3連複": lambda t, o: set(t) == set(o),
}
_HITS = {kind: np.array([[_WINS[kind](t, o) for t in ts] for o in ORDERS], float) for kind, ts in TICKETS.items()}
_I, _J, _K = np.array(ORDERS).T - 1


def order_probs(win, second=1.0, third=1.0, lane2=None, lane3=None):
    """1着確率(レース×6艇)から着順確率(レース×120通り)を求める。

    2着は残り5艇、3着は残り4艇から、1着確率の second 乗、third 乗に
    艇番ごとの補正(lane2, lane3)を掛けた値に比例して決まるとみなす。
    """
    s, t = win**second, win**third
    if lane2 is not None:
        s = s * lane2
    if lane3 is not None:
        t = t * lane3
    p2 = s[:, _J] / (s.sum(1, keepdims=True) - s[:, _I])
    p3 = t[:, _K] / (t.sum(1, keepdims=True) - t[:, _I] - t[:, _J])
    return win[:, _I] * p2 * p3


def ticket_probs(orders, kind):
    """着順確率から、TICKETS[kind] の順に各組の的中確率を求める。"""
    return orders @ _HITS[kind]
