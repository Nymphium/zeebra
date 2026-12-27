"""買い目の選び方・配分・精算。賭け金の単位は100円。"""

import numpy as np

from zeebra.bets import box, cover, flow, settle, top, weighted
from zeebra.races import Race
from zeebra.tickets import TICKETS

P = np.array([[0.4, 0.05, 0.3, 0.05, 0.15, 0.05]])


def bought(kind, stakes):
    return {t: int(s) for t, s in zip(TICKETS[kind], stakes[0], strict=True) if s}


def race(order, payouts, void=()):
    return Race("261226", 24, 1, (), (), 0, 0, order, frozenset(void), payouts)


def test_上位n点は確率の高い順に選ぶ():
    assert bought("単勝", top(P, 2)) == {(1,): 1, (3,): 1}


def test_確率の合計が目標に届く最小の点数まで広げる():
    assert bought("単勝", cover(P, 0.7)) == {(1,): 1, (3,): 1}
    assert bought("単勝", cover(P, 0.71)) == {(1,): 1, (3,): 1, (5,): 1}


def test_予算を確率に応じて100円単位で配り切る():
    # 0.4 : 0.3 : 0.15 を10口に → 4.71, 3.53, 1.76 → 端数の大きい順に切り上げて 5, 3, 2
    assert bought("単勝", weighted(P, cover(P, 0.8), 10)) == {(1,): 5, (3,): 3, (5,): 2}


def test_ボックスは上位の艇だけで作れる組をすべて買う():
    assert bought("3連複", box(P, "3連複", 3)) == {(1, 3, 5): 1}
    assert len(bought("3連単", box(P, "3連単", 3))) == 6


def test_流しは本命を1着に固定して次の艇へ広げる():
    assert bought("2連単", flow(P, "2連単", 2)) == {(1, 3): 1, (1, 5): 1}
    assert set(bought("3連単", flow(P, "3連単", 2))) == {(1, 3, 5), (1, 5, 3)}


def test_当たった組の口数だけ払戻を受け取る():
    stakes = np.zeros((1, 30), int)
    stakes[0, TICKETS["2連単"].index((1, 3))] = 2
    stakes[0, TICKETS["2連単"].index((3, 1))] = 1
    cost, back = settle([race((1, 3, 4), {"2連単": {(1, 3): 1400}})], "2連単", stakes)
    assert (cost[0], back[0]) == (300, 2800)


def test_拡連複は当たりが複数あればすべて受け取る():
    payouts = {"拡連複": {(1, 3): 330, (1, 4): 500, (3, 4): 190}}
    cost, back = settle([race((1, 3, 4), payouts)], "拡連複", np.ones((1, 15), int))
    assert (cost[0], back[0]) == (1500, 1020)


def test_返還艇を含む組は買った額がそのまま戻る():
    cost, back = settle([race((1, 3, 4), {"単勝": {(1,): 200}}, void={5, 6})], "単勝", np.ones((1, 6), int))
    assert (cost[0], back[0]) == (600, 200 + 100 + 100)
