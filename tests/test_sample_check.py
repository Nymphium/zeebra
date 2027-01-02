"""外部サンプルの確かめ用スクリプトを、自分で作った小さなデータで確かめる。"""

import csv

import pytest

from experiments.sample_check import (
    check_integrity,
    load,
    odds_tenths,
    parse_odds,
    shares,
    shown_tenths,
    stake_back,
    win_and_pair,
)


def test_番兵の値の組は確率の計算から外れる():
    for text in ("-0.1", "0.0", "9999.0", "9999", "", "欠場"):
        assert parse_odds(text) is None
    odds = {(1, 2): "2.0", (2, 1): "4.0", (1, 3): "-0.1", (3, 1): "0.0", (1, 4): "9999.0", (4, 1): ""}
    assert shares(odds) == pytest.approx({(1, 2): 2 / 3, (2, 1): 1 / 3})


def test_3連単から1着の確率と2連単の組の確率を作る():
    p = {(1, 2, 3): 0.5, (1, 2, 4): 0.2, (2, 1, 3): 0.3}
    win, pair = win_and_pair(p)
    assert win == pytest.approx({1: 0.7, 2: 0.3})
    assert pair == pytest.approx({(1, 2): 0.7, (2, 1): 0.3})


def test_票数からのオッズは切り捨てて下限は1倍で上限は表示の上限():
    assert odds_tenths(1000, 300) == 25  # 0.75 × 1000 / 300 = 2.5
    assert odds_tenths(1000, 299) == 25  # 2.508…
    assert odds_tenths(1000, 301) == 24  # 2.491…
    assert odds_tenths(1000, 900) == 10  # 0.83… は 1.0
    assert odds_tenths(10_000_000, 1) == 75_000_000


def test_1000倍以上のオッズは整数に切り捨てて表示する():
    assert shown_tenths(9999) == 9999
    assert shown_tenths(12345) == 12340
    assert shown_tenths(100_000) == 99990


def test_自分の賭け金を足したオッズで払い戻す():
    # 純票1000、1号艇300票。1号艇と2号艇に1000円ずつ足すと総票1020、1号艇310票 → 2.4倍
    assert stake_back(1000, {1: 300, 2: 100}, [1, 2], 1, 1000) == 2400
    assert stake_back(1000, {1: 300}, [1], 2, 1000) == 0


def _write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def test_返還のあるレースは整合の集計で分ける(tmp_path):
    ids = ("A", "B", "C")
    head = ["race_id", "bet_type", "combination"]
    votes = [[r, "exacta", c, n] for r in ids for c, n in (("1-2", 300), ("2-1", 600), ("3-1", 100))]
    _write(tmp_path / "votes_combos_final.csv", [*head, "votes"], votes)
    # B は3号艇が返還。確定オッズは返還前の総票1000、払戻は純票900で計算する
    odds = [["A", "exacta", "1-2", "2.5"], ["A", "exacta", "2-1", "1.2"], ["A", "exacta", "3-1", "7.5"]]
    odds += [["B", "exacta", "1-2", "2.5"], ["B", "exacta", "2-1", "9.9"], ["B", "exacta", "3-1", "7.5"]]
    # C は3号艇が欠場。欠場の票は締切前に返還され、確定オッズも純票900から計算する
    odds += [["C", "exacta", "1-2", "2.2"], ["C", "exacta", "2-1", "1.1"], ["C", "exacta", "3-1", "欠場"]]
    _write(tmp_path / "odds_combos_final.csv", [*head, "odds"], odds)
    _write(
        tmp_path / "payouts.csv",
        [*head, "payout_yen"],
        [["A", "exacta", "1-2", 250], ["B", "exacta", "1-2", 220], ["C", "exacta", "1-2", 220]],
    )
    totals = [["A", "exacta", 1000, 0, 1000], ["B", "exacta", 1000, 100, 900], ["C", "exacta", 1000, 100, 900]]
    _write(tmp_path / "votes_type_totals.csv", [*head[:2], "total_votes", "refund_votes", "net_votes"], totals)
    results = [[r, b, {("B", 3): "14", ("C", 3): "16"}.get((r, b), str(b))] for r in ids for b in (1, 2, 3)]
    _write(tmp_path / "results_boats.csv", ["race_id", "boat_no", "place_number"], results)
    _write(tmp_path / "odds_trifecta_snapshots.csv", ["race_id", "minutes_before", "combination", "odds"], [])

    got = check_integrity(load(tmp_path))
    assert got["exacta", False] == {"combos": 3, "matched": 3, "hits": 1, "paid": 1}
    assert got["exacta", True] == {"combos": 4, "matched": 3, "hits": 2, "paid": 2}
