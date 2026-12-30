"""record の入口から ev までを、時計・ページ取得・Discord 送信・配布ファイルの読み込みだけ差し替えて通す。"""

import json
from datetime import datetime, timedelta
from functools import partial
from types import SimpleNamespace

from test_model import simulate
from test_odds import ODDS2TF, ODDSTF, serve
from test_races import PROGRAM, RESULT

import zeebra.__main__ as main
from zeebra.races import parse
from zeebra.schedule import JST, parse_schedule, run_final, run_schedule

# 番組表（24場1R、締切 15:17）と同じ締切予定を載せた oddstf ページ。オッズは5号艇が欠場
PAGE = "<table><tbody><tr><td>締切予定時刻</td><td>15:17</td></tr></tbody></table>" + ODDSTF


class Clock:
    def __init__(self, start):
        self.time = start

    def now(self, tz=None):
        return self.time

    def sleep(self, seconds):
        self.time += timedelta(seconds=seconds)


def test_recordは記録して通知し_再起動しても重ねず_evはその買い目を精算する(tmp_path, monkeypatch, capsys):
    clock, sent = Clock(datetime(2026, 12, 30, 8, 20, tzinfo=JST)), []
    train, _ = simulate(300, 1.0, 1.0)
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
    assert header == "[zeebra 検証用] 20261230 24場 1R（締切 15:17 / 展示・風波なし）"
    assert 1 <= len(picks) <= 3
    assert len(pred["picks"]) == len(picks)
    tickets = [pick.split(":")[0].split()[-1] for pick in picks]  # "- 2連単 1-3: 100円（…" の "1-3"
    assert all(": 100円（" in pick for pick in picks)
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
    assert (bets, cost) == (len(picks), 100 * len(picks))


def test_finalコマンドはその日の番組表のレースの確定オッズを取る(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "load_program", lambda day, data: PROGRAM)
    monkeypatch.setattr(main, "run_final", lambda races, out_dir: calls.append((races, out_dir)))

    main._run_cli(["final", "20261230"])

    assert calls == [(parse_schedule(PROGRAM, "20261230"), main.DATA / "odds" / "final")]
