"""前日までで調整して当日を精算する評価が、未来と当日の結果を覗かないことを人工データで確かめる。"""

from types import SimpleNamespace

import pytest

from experiments.walk_forward import choose_threshold, judge, walk
from zeebra.tickets import TICKETS

DAYS = ["261201", "261202", "261203"]


def odds(strong):
    """1号艇が1着の組を strong 倍売れさせたオッズ。"""
    exacta = {f"{a}-{b}": 30.0 / (strong if a == 1 else 1) for a, b in TICKETS["2連単"]}
    return {
        # 票数が数百になる細かいオッズ。10票ほどだと、どの G でも見積もりが 2連単の側に寄って差が出ない
        "単勝": {"1": 1.5, "2": 7.4, "3": 7.5, "4": 7.5, "5": 7.5, "6": 7.5},
        "複勝": {str(b): [1.1, 1.5] for b in range(1, 7)},
        "2連単": exacta,
    }


def world(final_strong=20, winner=1):
    """各日120レース。締切前の行はどの日も同じで、確定オッズと勝者は日ごとに差し替えられる。"""
    rows, finals, results = {}, {}, {}
    for day in DAYS:
        for no in range(120):
            key = (day, 1, no)
            rows[key] = {"day": "20" + day, "odds": odds(20)}
            finals[key] = {"day": "20" + day, "odds": odds(final_strong)}
            results[key] = SimpleNamespace(
                day=day, venue=1, no=no, void=frozenset(), payouts={"単勝": {(winner,): 200}, "複勝": {(winner,): 110}}
            )
    return rows, finals, results


def change(day_from, world_, **kw):
    """day_from 以降の確定オッズと結果を差し替える。"""
    rows, finals, results = world_
    _, new_finals, new_results = world(**kw)
    finals |= {k: v for k, v in new_finals.items() if k[0] >= day_from}
    results |= {k: v for k, v in new_results.items() if k[0] >= day_from}
    return rows, finals, results


def by_day(records, day):
    return {r["way"]: (r["value"], [p for _, p, _ in r["races"]]) for r in records if r["day"] == day}


def test_調整は過去だけを見る():
    def past_and_future(leak):
        """q が高いレースと低いレースを半々にする。leak の日以降は、覗けば選ぶ値が変わる結果と確定オッズにする。"""
        rows, finals, results = world()
        for key in finals:
            high = key[2] % 2 == 0
            finals[key] = {"day": "20" + key[0], "odds": odds(20 if high else 6) | {"単勝": rows[key]["odds"]["単勝"]}}
            if key[0] >= leak:
                # 単勝の確定を 2連単の側へ寄せると G が大きくなり、低い q の負けでしきい値が上がる
                finals[key]["odds"]["単勝"] = {str(b): 1.0 if b == 1 else 70.0 for b in range(1, 7)}
                results[key].payouts = {kind: {(1 if high else 6,): 900} for kind in ("単勝", "複勝")}
        return walk(DAYS, rows, finals, results)

    base, changed = past_and_future("999999"), past_and_future("261202")
    assert by_day(base, "261202") == by_day(changed, "261202")
    assert by_day(base, "261203") != by_day(changed, "261203")  # 翌日には差し替えた結果が調整に入る


def test_買い目はその日の確定オッズと成績によらない():
    base = walk(DAYS, *world())
    changed = walk(DAYS, *change("261203", world(), final_strong=2, winner=6))
    assert by_day(base, "261203") == by_day(changed, "261203")
    assert [s for r in base for _, _, s in r["races"]] != [s for r in changed for _, _, s in r["races"]]


def test_調整に使える日がない最初の日は期待値の買い方に買い目がない():
    records = walk(DAYS, *world())
    ev = {r["day"]: r for r in records if r["way"] == "見積もった期待値1以上の単勝"}
    assert ev["261201"]["value"] is None
    assert not ev["261201"]["races"]
    assert ev["261202"]["value"] is not None


def test_買い目が足りないしきい値は選ばない():
    def race(no, q, pay):
        return ("261201", 1, no), (q, SimpleNamespace(void=frozenset(), payouts={"単勝": {(1,): pay}}))

    history = dict([race(n, 0.55, 110) for n in range(200)] + [race(200 + n, 0.95, 900) for n in range(99)])
    assert choose_threshold(history, "単勝", "261202") == 0.5  # 0.6 以上は99点しかない
    assert choose_threshold(history, "単勝", "261201") is None  # 当日は使わない


def summary(bets=100, hits=50, roi=0.8, margin=0.1):
    return {"bets": bets, "hits": hits, "roi": roi, "margin": margin}


@pytest.mark.parametrize(
    ("roi", "margin", "expected"),
    [
        (0.8, 0.1001, "まだ（幅が基準より広い）"),
        (0.8, 0.1, "儲からない"),
        (1.1, 0.1, "100%と区別できない"),
        (0.9, 0.1, "100%と区別できない"),
        (1.2, 0.1, "儲かる"),
    ],
)
def test_判定(roi, margin, expected):
    assert judge(summary(roi=roi, margin=margin), 0) == expected


@pytest.mark.parametrize(("bets", "hits"), [(100, 9), (100, 91), (0, 0)])
def test_当たりか外れが足りなければ幅が基準以内でもまだ(bets, hits):
    assert judge(summary(bets, hits), 0) == "まだ（当たり・外れの回数が足りない）"


def test_当たりと外れがちょうど10回で判定する():
    assert judge(summary(20, 10), 0) == "儲からない"


def test_返還は当たりにも外れにも数えない():
    assert judge(summary(20, 10), 1) == "まだ（当たり・外れの回数が足りない）"
    assert judge(summary(21, 10), 1) == "儲からない"


def test_両方足りなければ理由を2つ出す():
    assert judge(summary(5, 5, margin=0.5), 0) == "まだ（当たり・外れの回数が足りない、幅が基準より広い）"
