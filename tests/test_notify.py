"""期待値候補の抽出と Discord 通知メッセージ生成を検証する。"""

import json

import numpy as np

from zeebra.notify import find_picks, format_message, send_discord


def test_閾値を超える買い目を期待値順に上限件数まで返す():
    probs_by_kind = {
        "単勝": np.array([0.4, 0.2, 0.1, 0.1, 0.1, 0.1]),
        "複勝": np.array([0.7, 0.3, 0.2, 0.2, 0.2, 0.2]),
    }
    odds = {
        "単勝": {"1": 3.0, "2": 4.0},  # 1: EV=1.20, 2: EV=0.80
        "複勝": {"1": [1.6, 1.9], "2": [3.8, 4.5]},  # 1: EV=1.12, 2: EV=1.14
    }
    picks = find_picks(probs_by_kind, odds, threshold=1.05, stake_yen=100, max_picks=2)
    assert [(p["kind"], p["ticket"], p["yen"]) for p in picks] == [
        ("単勝", "1", 100),
        ("複勝", "2", 100),
    ]
    assert np.isclose(picks[0]["ev"], 1.2)


def test_通知メッセージに金額と根拠を含める():
    picks = [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.4, "odds": 3.0, "ev": 1.2}]
    msg = format_message("20261230", 24, 1, picks, page_deadline="15:17")
    assert "20261230" in msg
    assert "24場 1R" in msg
    assert "締切 15:17" in msg
    assert "単勝 1: 100円" in msg
    assert "EV 1.20" in msg


def test_webhook_urlが空なら送信しない():
    called = []
    assert send_discord("", "hello", opener=lambda req, timeout: called.append(req)) is False
    assert called == []


def test_webhookにJSONをPOSTする():
    captured = {}

    class DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_open(req, timeout):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return DummyResp()

    assert send_discord("https://example.com/hook", "test msg", opener=fake_open) is True
    assert captured["url"] == "https://example.com/hook"
    assert captured["body"] == {"content": "test msg"}
