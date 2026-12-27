"""買い方の成績の集計。"""

import numpy as np
import pytest

from zeebra.__main__ import score
from zeebra.races import Race


def test_回収率は総払戻を総購入額で割り_連敗は続いた外れの最大数():
    winners = [1, 2, 3, 1, 4]
    races = [
        Race("261226", 1, n, (), (), 0, 0, (w, 5, 6), frozenset(), {"単勝": {(w,): 250}}) for n, w in enumerate(winners)
    ]
    stakes = np.zeros((5, 6), int)
    stakes[:, 0] = [1, 1, 1, 3, 1]  # 1号艇だけを買い、4戦目は3口
    rate, _, hits, streak, points = score(races, "単勝", stakes)
    assert rate == pytest.approx((250 + 750) / 700)
    assert (hits, streak, points) == (0.4, 2, 1.0)
