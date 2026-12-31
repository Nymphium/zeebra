"""record の入口から ev までを、時計・ページ取得・Discord 送信・配布ファイルの読み込みだけ差し替えて通す。"""

import json
import time
from datetime import datetime, timedelta
from functools import partial
from types import SimpleNamespace

import pytest
from test_model import simulate
from test_odds import ODDS2TF, ODDSTF, serve
from test_races import PROGRAM, RESULT

import zeebra.__main__ as main
from zeebra.ev import load_odds
from zeebra.odds import save_snapshot
from zeebra.races import parse
from zeebra.schedule import JST, parse_schedule, recorded_keys, run_final, run_schedule

# 番組表（24場1R、締切 15:17）と同じ締切予定を載せた oddstf ページ。オッズは5号艇が欠場
PAGE = "<table><tbody><tr><td>締切予定時刻</td><td>15:17</td></tr></tbody></table>" + ODDSTF


@pytest.fixture(autouse=True)
def _no_results(monkeypatch):
    """結果の取得は別スレッドなので、そのテストでだけ差し替えて動かす。"""
    monkeypatch.setattr(main, "run_results", lambda *args, **kwargs: None)


class Clock:
    def __init__(self, start):
        self.time = start

    def now(self, tz=None):
        return self.time

    def sleep(self, seconds):
        self.time += timedelta(seconds=seconds)


def test_recordは記録して通知し_再起動しても重ねず_evはその買い目を精算する(tmp_path, monkeypatch, capsys):
    clock, sent = Clock(datetime(2026, 12, 30, 8, 20, tzinfo=JST)), []
    train, _ = simulate(300, 3.0, 3.0)  # 確率30%以上の買い目が出る強さ
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.com/hook")
    monkeypatch.setattr(main, "load_program", lambda day, data: PROGRAM)
    monkeypatch.setattr(main, "load", lambda data: train + parse("261230", PROGRAM, RESULT))
    monkeypatch.setattr(main, "send_discord", lambda url, text: sent.append(text))
    monkeypatch.setattr(main, "run_schedule", partial(run_schedule, now=clock.now, sleep=clock.sleep))
    monkeypatch.setattr(main, "run_final", partial(run_final, now=clock.now, sleep=clock.sleep))
    monkeypatch.setattr("zeebra.odds.datetime", SimpleNamespace(now=clock.now))
    monkeypatch.setattr("zeebra.odds.time", SimpleNamespace(sleep=clock.sleep))
    monkeypatch.setattr("zeebra.notify.datetime", SimpleNamespace(now=clock.now))
    monkeypatch.setattr("zeebra.predictions.datetime", SimpleNamespace(now=clock.now))
    monkeypatch.setattr(main, "SNAPSHOT_LEADS", ())  # 1つの偽の時計を複数のスレッドで進めない
    serve(monkeypatch, PAGE, ODDS2TF)

    main.record("20261230")
    main.record("20261230")  # 同じ日の再起動

    [row] = [json.loads(line) for line in (tmp_path / "data/odds/20261230.jsonl").read_text().splitlines()]
    assert (row["venue"], row["no"], row["page_deadline"]) == (24, 1, "15:17")
    assert datetime.fromisoformat(row["captured_at"]) == datetime(2026, 12, 30, 15, 12, 2, tzinfo=JST)
    assert len(list((tmp_path / "data/odds/raw/20261230").iterdir())) == 2
    [pred] = [json.loads(line) for line in (tmp_path / "data/predictions/20261230.jsonl").read_text().splitlines()]
    assert pred["notified"] is True
    assert datetime.fromisoformat(pred["captured_at"]) == datetime(2026, 12, 30, 15, 12, 2, tzinfo=JST)
    assert len(pred["win_probs"]) == 6
    [text] = sent
    header, *picks = text.splitlines()
    assert header == "[zeebra] 20261230 24場 1R（締切 15:17 / 展示・風波なし）"
    [bought] = pred["picks"]
    assert len(picks) == 1
    tickets = [pick.split(":")[0].split()[-1] for pick in picks]  # "- 2連単 1-3: 400円（…" の "1-3"
    assert f": {bought['yen']:,}円（" in picks[0]
    assert not any("5" in ticket for ticket in tickets)  # 欠場の5号艇は買わない

    final_path = tmp_path / "data/odds/final/20261230.jsonl"
    [final] = [json.loads(line) for line in final_path.read_text().splitlines()]
    assert datetime.fromisoformat(final["captured_at"]) >= datetime(2026, 12, 30, 15, 22, tzinfo=JST)

    capsys.readouterr()
    main.ev_backtest()
    with_final = capsys.readouterr().out
    final_path.unlink()
    main.ev_backtest()
    assert capsys.readouterr().out == with_final
    day = next(line for line in with_final.splitlines() if line.startswith("| 261230 |"))
    bets, _, cost = (int(cell) for cell in day.split("|")[2:5])
    assert (bets, cost) == (1, bought["yen"])


def test_finalコマンドはその日の番組表のレースの確定オッズを取る(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "load_program", lambda day, data: PROGRAM)
    monkeypatch.setattr(main, "run_final", lambda races, out_dir: calls.append((races, out_dir)))

    main._run_cli(["final", "20261230"])

    assert calls == [(parse_schedule(PROGRAM, "20261230"), main.DATA / "odds" / "final")]


def _on_odds(*args):
    pass


def _fake_record(monkeypatch, run_schedule, lead_minutes=5):
    """record を、番組表・通知の準備・取得を差し替えて動かし、run_final の呼び出しを返す。"""
    finals = []
    monkeypatch.setattr(main, "load_program", lambda day, data: PROGRAM)
    monkeypatch.setattr(main, "_make_on_odds", lambda *args, **kwargs: _on_odds)
    monkeypatch.setattr(main, "run_schedule", run_schedule)
    monkeypatch.setattr(main, "run_final", lambda races, out_dir: finals.append(out_dir))
    main.record("20261230", lead_minutes)
    return finals


def _calls(monkeypatch, lead_minutes=5):
    calls = []

    def fake(races, out_dir, **kwargs):
        calls.append((out_dir, kwargs["lead_minutes"], kwargs.get("on_odds")))

    _fake_record(monkeypatch, fake, lead_minutes)
    return sorted(calls, key=lambda call: call[1])


def test_recordは5分前のほかに60分前と15分前と2分前を別の保存先へ通知なしで記録する(monkeypatch):
    odds = main.DATA / "odds"
    assert _calls(monkeypatch) == [
        (odds / "lead2", 2, None),
        (odds, 5, _on_odds),
        (odds / "lead15", 15, None),
        (odds / "lead60", 60, None),
    ]


def test_recordは通知の時点が追加の時点と同じなら二重に起動しない(monkeypatch):
    odds = main.DATA / "odds"
    assert _calls(monkeypatch, 2) == [(odds, 2, _on_odds), (odds / "lead15", 15, None), (odds / "lead60", 60, None)]


def test_recordは全部の時点の記録が終わってから確定オッズを1回取る(monkeypatch):
    done, done_at_final = [], []

    def fake(races, out_dir, **kwargs):
        if kwargs["lead_minutes"] != 5:
            time.sleep(0.05)
        done.append(kwargs["lead_minutes"])

    monkeypatch.setattr(main, "load_program", lambda day, data: PROGRAM)
    monkeypatch.setattr(main, "_make_on_odds", lambda *args, **kwargs: _on_odds)
    monkeypatch.setattr(main, "run_schedule", fake)
    monkeypatch.setattr(main, "run_final", lambda races, out_dir: done_at_final.append(sorted(done)))
    main.record("20261230")
    assert done_at_final == [[2, 5, 15, 60]]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_recordは追加の時点の記録が落ちても5分前の記録と確定オッズの取得を続ける(monkeypatch):
    done = []

    def fake(races, out_dir, **kwargs):
        if kwargs["lead_minutes"] != 5:
            raise RuntimeError("追加の時点の失敗")
        done.append(out_dir)

    assert _fake_record(monkeypatch, fake) == [main.DATA / "odds" / "final"]
    assert done == [main.DATA / "odds"]


def test_追加の時点の行は通知の記録済み判定とevに混ざらない(tmp_path):
    save_snapshot(tmp_path / "lead60", "20261230", 24, 1, {"単勝": {"1": 1.5}}, captured_at="2026-12-30T14:17:00+09:00")
    assert load_odds(tmp_path) == {}
    assert recorded_keys(tmp_path, "20261230") == set()


def test_recordは結果の取得を始め_確定オッズの取得が終わってから止める(monkeypatch):
    events, started = [], []

    def fake_results(day, predictions_dir, out_dir, *, stop, wait):
        started.append((day, predictions_dir, out_dir))
        wait(5)
        events.append("results stopped" if stop.is_set() else "results timeout")

    def fake_final(races, out_dir):
        time.sleep(0.05)
        events.append("final")

    monkeypatch.setattr(main, "load_program", lambda day, data: PROGRAM)
    monkeypatch.setattr(main, "_make_on_odds", lambda *args, **kwargs: _on_odds)
    monkeypatch.setattr(main, "run_schedule", lambda *args, **kwargs: None)
    monkeypatch.setattr(main, "run_final", fake_final)
    monkeypatch.setattr(main, "run_results", fake_results)

    main.record("20261230")

    assert started == [("20261230", main.DATA / "predictions", main.DATA / "results")]
    assert events == ["final", "results stopped"]


def test_recordは結果の取得が例外で落ちても5分前の記録と確定オッズの取得を続ける(monkeypatch, capsys):
    done = []

    def fail(*args, **kwargs):
        raise RuntimeError("壊れた\nファイル")

    monkeypatch.setattr(main, "run_results", fail)
    finals = _fake_record(monkeypatch, lambda races, out_dir, **kwargs: done.append(out_dir))

    assert finals == [main.DATA / "odds" / "final"]
    assert main.DATA / "odds" in done
    assert "results disabled: RuntimeError: 壊れた ファイル\n" in capsys.readouterr().out


def test_resultsコマンドはその日の買い目の結果を1周だけ打ち切りなしで取る(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "run_results", lambda *args, **kwargs: calls.append((args, kwargs)))

    main._run_cli(["results", "20261230"])

    assert calls == [
        (("20261230", main.DATA / "predictions", main.DATA / "results"), {"once": True, "give_up_minutes": None})
    ]
