"""期待値候補の抽出と Discord 通知メッセージ生成を検証する。"""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from test_model import simulate
from test_races import PROGRAM

import zeebra.__main__ as main
from zeebra.notify import find_picks, fit_notifier, format_message, notifier, race_picks, send_discord
from zeebra.races import _program
from zeebra.schedule import JST
from zeebra.tickets import order_probs

ENTRIES = _program(PROGRAM)  # 24場1Rの6艇


class FixedModel:
    """どのレースにも同じ1着確率を返すモデル。単勝の的中確率は1着確率そのもの。"""

    def __init__(self, win):
        self._win = np.array([win])

    def win(self, races):
        return np.repeat(self._win, len(races), axis=0)

    def orders(self, races):
        return order_probs(self.win(races))


MODEL = FixedModel([0.5, 0.2, 0.09, 0.09, 0.06, 0.06])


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


def test_的中確率が20パーセントに満たない買い目は期待値が高くても選ばない():
    probs_by_kind = {"2連単": np.array([0.2, 0.199])}
    odds = {"2連単": {"1-2": 10.0, "1-3": 50.0}}  # EV は 1-2: 2.00, 1-3: 9.95
    assert [p["ticket"] for p in find_picks(probs_by_kind, odds)] == ["1-2"]


def test_期待値が1点5を超える買い目だけを選ぶ():
    probs_by_kind = {"2連単": np.array([0.25, 0.25])}
    odds = {"2連単": {"1-2": 6.0, "1-3": 6.1}}  # EV は 1-2: 1.500, 1-3: 1.525
    assert [p["ticket"] for p in find_picks(probs_by_kind, odds)] == ["1-3"]


def test_通知ルールは単勝と複勝を選ばず2連単と2連複だけを選ぶ():
    odds = {
        "単勝": {"1": 100.0},
        "複勝": {"1": [100.0, 120.0]},
        "2連単": {"1-2": 10.0},  # 確率 30%
        "2連複": {"1-2": 6.0},  # 確率 45%
    }
    model = FixedModel([0.6, 0.2, 0.05, 0.05, 0.05, 0.05])
    assert sorted(p["kind"] for p in race_picks(model, SimpleNamespace(), odds)) == ["2連単", "2連複"]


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


def test_締切前オッズを受け取ると通知ルールの買い目を送る():
    sent = []
    on_odds = notifier(MODEL, ENTRIES, sent.append)
    # 1-2 は 0.325×6.0=1.95 → 送る / 1-3 は確率 13.9% で20%未満
    odds = {"2連複": {"1-2": 6.0, "1-3": 30.0}}
    on_odds("20261230", 24, 1, odds, "2026-12-30T15:17:00+09:00", "15:17")
    [text] = sent
    assert text.splitlines() == [
        "[zeebra] 20261230 24場 1R（締切 15:17 / 展示・風波なし）",
        "- 2連複 1-2: 100円（確率 32.5% / オッズ 6.00 / EV 1.95）",
    ]


def test_買い目がないレースと番組表にないレースは送らない():
    sent = []
    on_odds = notifier(MODEL, ENTRIES, sent.append)
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 4.0}}, None, None)  # 0.325×4.0=1.30 は閾値以下
    on_odds("20261230", 1, 1, {"2連複": {"1-2": 6.0}}, None, None)  # 1場は番組表にない
    assert sent == []


def test_通知の買い目は学習データの展示タイムと風と波に左右されない():
    races, _ = simulate(300, 1.0, 1.0)
    other = [replace(r, exhibition=r.exhibition[::-1], wind=9, wave=9) for r in races]
    odds = {"2連複": {f"{i}-{j}": 100.0 for i in range(1, 7) for j in range(i + 1, 7)}}
    a, b = [], []
    notifier(fit_notifier(races), ENTRIES, a.append)("20261230", 24, 1, odds, None, "15:17")
    notifier(fit_notifier(other), ENTRIES, b.append)("20261230", 24, 1, odds, None, "15:17")
    assert a and a == b


def _record(monkeypatch, load, webhook="https://example.com/hook"):
    """record を、番組表・成績・スケジュール実行を差し替えて動かし、run_schedule に渡った on_odds を返す。"""
    calls = []
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", webhook)
    monkeypatch.setattr(main, "load_program", lambda day, data: PROGRAM)
    monkeypatch.setattr(main, "load", load)
    monkeypatch.setattr(main, "run_schedule", lambda races, out_dir, **kwargs: calls.append((races, kwargs)))
    monkeypatch.setattr(main, "run_final", lambda races, out_dir: None)
    monkeypatch.setattr(main, "SNAPSHOT_LEADS", ())
    main.record("20261230")
    [(races, kwargs)] = calls
    assert [(r.venue, r.no) for r in races] == [(24, 1)]
    assert set(kwargs) == {"lead_minutes", "on_odds"}
    return kwargs["on_odds"]


def test_recordは当日より前の成績で学習し_買い目をWebhookへ送る(tmp_path, monkeypatch):
    days, trained, sent = ["261228", "261229", "261230", "261231"], [], []
    monkeypatch.setattr(main, "DATA", tmp_path / "data")
    monkeypatch.setattr(main, "fit_notifier", lambda train: trained.append([r.day for r in train]) or MODEL)
    monkeypatch.setattr(main, "send_discord", lambda url, text: sent.append((url, text)))
    on_odds = _record(monkeypatch, lambda data: [replace(simulate(1, 1.0, 1.0)[0][0], day=d) for d in days])
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, None, "15:17")
    assert trained == [["261228", "261229"]]
    [(url, text)] = sent
    assert url == "https://example.com/hook"
    assert "20261230 24場 1R" in text and "2連複 1-2: 100円" in text
    assert (tmp_path / "data/predictions/20261230.jsonl").exists()


def test_recordは通知用モデルを準備できなくても通知なしで記録を続ける(monkeypatch, capsys):
    def broken(data):
        raise RuntimeError("成績ファイルが\n壊れています")

    assert _record(monkeypatch, broken) is None
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert out.startswith("predict/notify disabled:")
    assert "成績ファイルが 壊れています" in out


def test_recordはWebhookが未設定でも予測ログを保存して送信はしない(tmp_path, monkeypatch):
    trained, sent = [], []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "DATA", tmp_path / "data")
    monkeypatch.setattr(main, "fit_notifier", lambda train: trained.append([r.day for r in train]) or MODEL)
    monkeypatch.setattr(main, "send_discord", lambda url, text: sent.append((url, text)))
    on_odds = _record(monkeypatch, lambda data: [replace(simulate(1, 1.0, 1.0)[0][0], day="261229")], webhook="")
    assert on_odds is not None
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, "2026-12-30T15:17:00+09:00", "15:17")
    assert trained == [["261229"]]
    assert sent == []
    [row] = [json.loads(line) for line in (tmp_path / "data/predictions/20261230.jsonl").read_text().splitlines()]
    assert row["notified"] is False
    assert row["train_end_day"] == "261229"
    assert len(row["win_probs"]) == 6
    assert row["picks"][0]["ticket"] == "1-2"


def test_notifierはDiscord送信が失敗しても予測ログを残してから例外を送出する():
    logged = []

    def fail_send(text):
        raise RuntimeError("discord down")

    def on_predict(day, venue, no, win, picks, scheduled_deadline, page_deadline, notified, *, captured_at=None):
        logged.append((day, venue, no, notified, len(picks), captured_at))

    on_odds = notifier(MODEL, ENTRIES, fail_send, on_predict=on_predict)
    with pytest.raises(RuntimeError, match="discord down"):
        on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, "2026-12-30T15:17:00+09:00", "15:17")
    assert len(logged) == 1
    assert logged[0][:5] == ("20261230", 24, 1, False, 1)
    assert logged[0][5] is not None


def test_notifierはsendの遅延より前の時刻をcaptured_atとして渡す(monkeypatch):
    now = [datetime(2026, 12, 30, 15, 16, 55, tzinfo=JST)]
    monkeypatch.setattr("zeebra.notify.datetime", SimpleNamespace(now=lambda tz=None: now[0]))
    captured = []

    def slow_send(text):
        now[0] += timedelta(seconds=15)

    def on_predict(day, venue, no, win, picks, scheduled_deadline, page_deadline, notified, *, captured_at=None):
        captured.append((notified, captured_at))

    on_odds = notifier(MODEL, ENTRIES, slow_send, on_predict=on_predict)
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, "2026-12-30T15:17:00+09:00", "15:17")
    assert captured == [(True, "2026-12-30T15:16:55+09:00")]


def test_通知がオフなら買い目があっても送らず予測結果には未通知として渡す():
    sent, logged = [], []

    def on_predict(day, venue, no, win, picks, scheduled_deadline, page_deadline, notified, *, captured_at=None):
        logged.append((notified, len(picks)))

    on_odds = notifier(MODEL, ENTRIES, sent.append, on_predict=on_predict, enabled=lambda: False)
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, None, "15:17")
    assert sent == []
    [(notified, count)] = logged
    assert notified is False
    assert count >= 1


def test_通知のオンオフは送るたびに確かめる():
    sent, state = [], {"on": False}
    on_odds = notifier(MODEL, ENTRIES, sent.append, enabled=lambda: state["on"])
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, None, "15:17")
    state["on"] = True
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, None, "15:17")
    assert len(sent) == 1


def test_recordはnotify_offがある間は送らず予測ログを残し_消すと送る(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(main, "DATA", tmp_path / "data")
    monkeypatch.setattr(main, "fit_notifier", lambda train: MODEL)
    monkeypatch.setattr(main, "send_discord", lambda url, text: sent.append(text))
    on_odds = _record(monkeypatch, lambda data: [replace(simulate(1, 1.0, 1.0)[0][0], day="261229")])
    flag = tmp_path / "data" / "notify_off"
    flag.parent.mkdir(exist_ok=True)
    flag.touch()
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, None, "15:17")
    assert sent == []
    [row] = [json.loads(line) for line in (tmp_path / "data/predictions/20261230.jsonl").read_text().splitlines()]
    assert row["notified"] is False
    assert row["picks"]
    flag.unlink()
    on_odds("20261230", 24, 1, {"2連複": {"1-2": 6.0}}, None, "15:17")
    assert len(sent) == 1


def test_notifyコマンドで通知のオンオフを切り替えて状態を表示する(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, "DATA", tmp_path / "data")
    flag = tmp_path / "data" / "notify_off"

    def run(*args):
        main._run_cli(["notify", *args])
        return capsys.readouterr().out

    assert run() == "notify on\n"
    assert not flag.exists()
    assert [run("off"), run("off")] == ["notify off\n"] * 2
    assert flag.exists()
    assert run() == "notify off\n"
    assert [run("on"), run("on")] == ["notify on\n"] * 2
    assert not flag.exists()
    with pytest.raises(SystemExit):
        run("x")
