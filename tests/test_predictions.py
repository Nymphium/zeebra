"""締切前予測の保存と読み込みを確かめる。"""

import json

from zeebra.predictions import load_predictions, save_prediction


def test_予測を日付ごとのJSONLに追記して読み込める(tmp_path):
    picks = [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.5, "odds": 2.4, "ev": 1.2}]
    row = save_prediction(
        tmp_path,
        "20261230",
        24,
        1,
        [0.5, 0.2, 0.1, 0.1, 0.05, 0.05],
        picks,
        train_end_day="261229",
        train_races=50000,
        captured_at="2026-12-30T15:12:00+09:00",
        scheduled_deadline="2026-12-30T15:17:00+09:00",
        page_deadline="15:17",
        notified=True,
    )
    assert row["notified"] is True
    assert len(row["win_probs"]) == 6
    loaded = load_predictions(tmp_path)
    assert ("261230", 24, 1) in loaded
    assert loaded[("261230", 24, 1)]["picks"] == picks
    assert loaded[("261230", 24, 1)]["train_end_day"] == "261229"


def test_早すぎる行と締切後の行はデフォルトで読み込みから除く(tmp_path):
    save_prediction(
        tmp_path,
        "20261230",
        24,
        1,
        [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
        [],
        captured_at="2026-12-30T15:12:00+09:00",
        scheduled_deadline="2026-12-30T15:17:00+09:00",
        page_deadline="16:28",
    )
    save_prediction(
        tmp_path,
        "20261230",
        24,
        2,
        [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
        [],
        captured_at="2026-12-30T15:18:00+09:00",
        scheduled_deadline="2026-12-30T15:17:00+09:00",
        page_deadline="15:17",
    )
    save_prediction(
        tmp_path,
        "20261230",
        24,
        1,
        [0.6, 0.1, 0.1, 0.1, 0.05, 0.05],
        [],
        captured_at="2026-12-30T16:23:00+09:00",
        scheduled_deadline="2026-12-30T15:17:00+09:00",
        page_deadline="16:28",
    )
    # 壊れた行や dict 以外の JSON 行が混じっても読み飛ばせる
    with (tmp_path / "20261230.jsonl").open("a", encoding="utf-8") as f:
        f.write("{broken\nnull\n123\n[]\n")

    loaded = load_predictions(tmp_path)
    assert list(loaded) == [("261230", 24, 1)]
    assert loaded[("261230", 24, 1)]["win_probs"][0] == 0.6
    # only_notifiable=False なら締切後の行も読める
    assert len(load_predictions(tmp_path, only_notifiable=False)) == 2
    assert json.loads((tmp_path / "20261230.jsonl").read_text().splitlines()[0])["no"] == 1


def test_日を渡すとその日のファイルだけを読む(tmp_path):
    for day in ("20261230", "20261231"):
        save_prediction(tmp_path, day, 24, 1, [0.5, 0.1, 0.1, 0.1, 0.1, 0.1], [])
    # 保存した時刻に締切がないので、どちらも通知の対象
    assert list(load_predictions(tmp_path, day="20261231")) == [("261231", 24, 1)]
    assert load_predictions(tmp_path, day="20261229") == {}
