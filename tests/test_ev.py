"""記録した締切前オッズで、通知ルールの買い目を精算する検証を確かめる。"""

import json
from dataclasses import replace

import pytest
from test_model import simulate
from test_notify import FixedModel

from zeebra.ev import evaluate, load_odds, settle_picks, summarize
from zeebra.races import Race


def _race(day="261229", venue=24, no=1, order=(1, 2, 3), payouts=None, void=frozenset()):
    racers = tuple((1, 5.0, 30.0, 5.0, 30.0, 33.0, 33.0) for _ in range(6))
    return Race(day, venue, no, racers, (6.8,) * 6, 2, 2, order, void, payouts or {})


def _row(no, captured, odds, page_deadline="15:17"):
    """24場の1行。番組表の締切は 15:17。"""
    return {
        "captured_at": f"2026-12-29T{captured}:00+09:00",
        "day": "20261229",
        "venue": 24,
        "no": no,
        "odds": odds,
        "scheduled_deadline": "2026-12-29T15:17:00+09:00",
        "page_deadline": page_deadline,
    }


def _write(directory, rows):
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (directory / "20261229.jsonl").write_text(text, encoding="utf-8")


def test_日付ごとのJSONLから締切前オッズを読み込む(tmp_path):
    _write(tmp_path, [_row(1, "15:12", {"単勝": {"1": 2.5}, "2連単": {"1-2": 5.0}})])
    assert load_odds(tmp_path) == {("261229", 24, 1): {"単勝": {"1": 2.5}, "2連単": {"1-2": 5.0}}}


def test_通知の対象にならない行は読み込まない(tmp_path):
    rows = [
        _row(1, "15:12", {"単勝": {"1": 2.0}}, page_deadline="16:28"),  # 早すぎた行
        _row(1, "16:23", {"単勝": {"1": 2.8}}, page_deadline="16:28"),  # 取り直した行
        _row(2, "15:12", {"単勝": {"1": 2.0}}, page_deadline="16:28"),  # 早すぎた行だけで、取り直せなかった
        _row(3, "15:12", {"単勝": {"1": 2.0}}, page_deadline="15:10"),  # ページの締切を過ぎてから取れた行
    ]
    _write(tmp_path, rows)
    assert load_odds(tmp_path) == {("261229", 24, 1): {"単勝": {"1": 2.8}}}


def test_買い目ごとに精算し_返還だけの買い目は的中に数えない():
    race = _race(
        order=(2, 3, 4),
        void=frozenset({1}),
        payouts={"単勝": {(2,): 250}, "複勝": {(2,): 130, (3,): 180}, "2連複": {(2, 3): 640}},
    )
    picks = [
        {"kind": "単勝", "ticket": "1", "yen": 100},  # 返還艇。100円が戻るだけ
        {"kind": "単勝", "ticket": "2", "yen": 100},  # 的中 250円
        {"kind": "複勝", "ticket": "4", "yen": 100},  # 外れ
        {"kind": "2連複", "ticket": "2-3", "yen": 100},  # 的中 640円
    ]
    # (購入点数, 的中点数, 購入額, 払戻額)。払戻額は 100 + 250 + 0 + 640
    assert settle_picks(race, picks) == (4, 2, 400, 990)


def test_回収率と95パーセント幅をレース単位のばらつきから求める():
    # レースごとの (購入点数, 的中点数, 購入額, 払戻額)。3レース目は買い目なし
    result = summarize([(2, 1, 200, 300), (1, 0, 100, 0), (0, 0, 0, 0)])
    assert (result["bets"], result["hits"], result["cost"], result["back"]) == (3, 1, 300, 300)
    assert result["roi"] == pytest.approx(1.0)
    # 回収率1.0のとき、レースごとの (払戻 − 購入) は +100, −100, 0
    assert result["margin"] == pytest.approx(1.96 * (100**2 + 100**2) ** 0.5 / 300)


def test_買い目が1点もなければ回収率を0として割り算をしない():
    assert summarize([(0, 0, 0, 0)]) == {"bets": 0, "hits": 0, "cost": 0, "back": 0, "roi": 0.0, "margin": 0.0}


def test_オッズの記録がある日ごとに_その日より前のレースだけで学習して通知ルールの買い目を精算する():
    races = [
        _race(day="261227", no=1),
        _race(day="261228", no=1, order=(1, 2, 3), payouts={"2連複": {(1, 2): 300}}),
        _race(day="261228", no=2, order=(1, 2, 3), payouts={"2連複": {(1, 2): 300}}),  # オッズの記録がない
        _race(day="261229", no=1, order=(3, 1, 2), payouts={"2連複": {(1, 3): 900}}),
    ]
    odds_map = {
        ("261228", 24, 1): {"2連複": {"1-2": 6.0}},  # 0.325×6.0=1.95 → 買って的中
        ("261229", 24, 1): {"2連複": {"1-2": 5.0, "1-3": 30.0}},  # 1.63 → 買って外れ / 1-3 は確率30%未満
        ("261230", 24, 1): {"2連複": {"1-2": 6.0}},  # 成績がまだない日
    }
    trained = []

    def fit_model(train):
        trained.append([r.day for r in train])
        return FixedModel([0.5, 0.2, 0.09, 0.09, 0.06, 0.06])

    by_day = evaluate(races, odds_map, fit_model)
    assert trained == [["261227"], ["261227", "261228", "261228"]]
    assert by_day == {"261228": [(1, 1, 400, 1200)], "261229": [(1, 0, 400, 0)]}


def test_検証は通知と同じく_学習でも予測でも展示タイムと風と波に左右されない():
    races, _ = simulate(350, 3.0, 3.0)
    races = [
        replace(r, day="261228" if i < 250 else "261229", no=i, payouts={"単勝": {(r.order[0],): 300}})
        for i, r in enumerate(races)
    ]
    other = [replace(r, exhibition=r.exhibition[::-1], wind=9, wave=9) for r in races]
    quinella = {f"{i}-{j}": 100.0 for i in range(1, 7) for j in range(i + 1, 7)}  # オッズが高いので確率の条件だけで買う
    exacta = {f"{i}-{j}": 100.0 for i in range(1, 7) for j in range(1, 7) if i != j}
    odds_map = {(r.day, r.venue, r.no): {"2連複": quinella, "2連単": exacta} for r in races[250:]}
    result = evaluate(races, odds_map)
    assert result == evaluate(other, odds_map)
    assert summarize(result["261229"])["bets"] >= 50
