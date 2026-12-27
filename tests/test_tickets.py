"""券種ごとの的中確率。期待値は手計算できる確率から求めた値。"""

import numpy as np
import pytest

from zeebra.tickets import TICKETS, order_probs, ticket_probs


def prob(win, kind, ticket, second=1.0, third=1.0):
    table = ticket_probs(order_probs(np.array([win]), second, third), kind)
    return table[0, TICKETS[kind].index(ticket)]


EVEN = [1 / 6] * 6
STRONG = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]


@pytest.mark.parametrize(
    ("kind", "ticket", "expected"),
    [
        ("単勝", (3,), 1 / 6),
        ("複勝", (3,), 1 / 3),  # ボートの複勝は2着以内
        ("2連単", (3, 5), 1 / 30),
        ("2連複", (3, 5), 1 / 15),
        ("拡連複", (3, 5), 1 / 5),
        ("3連単", (3, 5, 1), 1 / 120),
        ("3連複", (1, 3, 5), 1 / 20),
    ],
)
def test_全艇が互角なら組の数だけで決まる(kind, ticket, expected):
    assert prob(EVEN, kind, ticket) == pytest.approx(expected)


def test_強い艇は1着を外しても2着に来やすい():
    assert prob(STRONG, "2連単", (1, 2)) == pytest.approx(0.5 * 0.1 / 0.5)
    assert prob(STRONG, "2連単", (2, 1)) == pytest.approx(0.1 * 0.5 / 0.9)
    assert prob(STRONG, "複勝", (1,)) == pytest.approx(0.5 + 5 * 0.1 * 0.5 / 0.9)


def test_2着の強さの効きを0にすると残りの艇は互角になる():
    assert prob(STRONG, "2連単", (2, 1), second=0.0) == pytest.approx(0.1 / 5)


def test_1着の確率は2着と3着の効きを変えても変わらない():
    assert prob(STRONG, "単勝", (1,), second=0.6, third=0.3) == pytest.approx(0.5)
