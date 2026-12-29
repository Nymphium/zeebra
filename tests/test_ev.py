"""締切前オッズと予測確率・結果を使った期待値バックテストを検証する。"""

import json

import numpy as np

from zeebra.ev import evaluate_ev, load_odds
from zeebra.races import Race


def _race(day="261229", venue=24, no=1, order=(1, 2, 3), payouts=None, void=frozenset()):
    racers = tuple((1, 5.0, 30.0, 5.0, 30.0, 33.0, 33.0) for _ in range(6))
    return Race(day, venue, no, racers, (6.8,) * 6, 2, 2, order, void, payouts or {})


def test_日付ごとのJSONLから締切前オッズを読み込む(tmp_path):
    row = {
        "captured_at": "2026-12-29T15:12:00+09:00",
        "day": "20261229",
        "venue": 24,
        "no": 1,
        "odds": {"単勝": {"1": 2.5}, "2連単": {"1-2": 5.0}},
    }
    (tmp_path / "20261229.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded = load_odds(tmp_path)
    assert loaded[("261229", 24, 1)]["単勝"] == {"1": 2.5}


def test_同じレースに複数記録がある場合は最新のオッズを使う(tmp_path):
    rows = [
        {"day": "20261229", "venue": 24, "no": 1, "odds": {"単勝": {"1": 2.0}}},
        {"day": "20261229", "venue": 24, "no": 1, "odds": {"単勝": {"1": 2.8}}},
    ]
    (tmp_path / "20261229.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    loaded = load_odds(tmp_path)
    assert loaded[("261229", 24, 1)]["単勝"] == {"1": 2.8}


def test_期待値が閾値を超えた組だけを買って回収率を計算する():
    races = [
        _race(no=1, order=(1, 2, 3), payouts={"単勝": {(1,): 300}}),
        _race(no=2, order=(2, 1, 3), payouts={"単勝": {(2,): 200}}),
    ]
    # 1R: 1号艇 p=0.5, odds=3.0 -> EV=1.5 (的中, +300円)
    # 2R: 1号艇 p=0.4, odds=3.0 -> EV=1.2 (外れ, 0円) / 2号艇 p=0.5, odds=2.0 -> EV=1.0 (閾値1.05未満で買わない)
    probs = np.array(
        [
            [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.4, 0.5, 0.025, 0.025, 0.025, 0.025],
        ]
    )
    odds_map = {
        ("261229", 24, 1): {"単勝": {"1": 3.0, "2": 1.5}},
        ("261229", 24, 2): {"単勝": {"1": 3.0, "2": 2.0}},
    }
    res = evaluate_ev(races, probs, "単勝", odds_map, threshold=1.05)
    assert res["bets"] == 2
    assert res["hits"] == 1
    assert res["cost"] == 200
    assert res["back"] == 300
    assert np.isclose(res["roi"], 1.5)


def test_返還艇を含む組は100円戻りで精算する():
    races = [_race(no=1, order=(2, 3, 4), void=frozenset({1}), payouts={"単勝": {(2,): 200}})]
    probs = np.array([[0.5, 0.1, 0.1, 0.1, 0.1, 0.1]])
    odds_map = {("261229", 24, 1): {"単勝": {"1": 3.0}}}
    res = evaluate_ev(races, probs, "単勝", odds_map, threshold=1.0)
    assert res["bets"] == 1
    assert res["cost"] == 100
    assert res["back"] == 100
    assert np.isclose(res["roi"], 1.0)
