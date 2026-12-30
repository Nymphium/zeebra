"""日次取得・ML精度指標・増分評価キャッシュを確かめる。"""

import io
import json
import urllib.error
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest
from test_model import simulate
from test_notify import FixedModel

import zeebra.__main__ as main
from zeebra.daily import (
    _atomic_write_bytes,
    brier_score,
    calibration_bins,
    evaluate_day,
    fetch_recent,
    load_jsonl,
    update_daily_metrics,
)
from zeebra.predictions import load_predictions, save_prediction
from zeebra.races import Race
from zeebra.schedule import JST


def _race(day, no=1, venue=24, order=(1, 2, 3), payouts=None):
    racers = tuple((1, 5.0, 30.0, 5.0, 30.0, 33.0, 33.0) for _ in range(6))
    return Race(day, venue, no, racers, (6.8,) * 6, 2, 2, order, frozenset(), payouts or {})


def test_fetch_recentは404と通信エラーをスキップして取得を続け_毎回スリープし原子的に書き込む(tmp_path):
    requested, sleeps = [], []

    class Resp:
        def __init__(self, body):
            self._body = body

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_open(req, timeout):
        name = req.full_url.rsplit("/", 1)[-1]
        requested.append(name)
        if name == "k261229.lzh":
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO())
        if name == "b261229.lzh":
            raise TimeoutError("timed out")
        return Resp(b"lzh-bytes")

    result = fetch_recent(2, data_dir=tmp_path, today=date(2026, 12, 30), opener=fake_open, sleep=sleeps.append)
    assert requested == ["k261229.lzh", "b261229.lzh", "k261228.lzh", "b261228.lzh"]
    assert sleeps == [1, 1, 1, 1]
    assert result["downloaded"] == ["k261228.lzh", "b261228.lzh"]
    assert result["missing"] == ["k261229.lzh"]
    assert len(result["errors"]) == 1
    assert not (tmp_path / "k261229.lzh").exists()
    assert (tmp_path / "k261228.lzh").read_bytes() == b"lzh-bytes"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b261228.lzh", "k261228.lzh"]


def test_atomic_write_bytesは置換に失敗しても一時ファイルと破損ファイルを残さない(tmp_path, monkeypatch):
    target = tmp_path / "k261229.lzh"

    def fail_replace(self, dst):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        _atomic_write_bytes(target, b"partial")
    assert list(tmp_path.iterdir()) == []


def test_Brierスコアとキャリブレーションの集計が正確である():
    probs = np.array([[0.8, 0.1, 0.05, 0.05, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
    hit = np.array([0, 1])
    # 1行目: (0.2)^2 + 0.1^2 + 0.05^2 + 0.05^2 = 0.055 / 2行目: 0.5^2 + 0.5^2 = 0.5
    assert brier_score(probs, hit) == pytest.approx((0.055 + 0.5) / 2)
    bins = {b["lo"]: b for b in calibration_bins(probs, hit)}
    assert bins[0.8]["n"] == 1 and bins[0.8]["hit_sum"] == 1.0
    assert bins[0.5]["n"] == 1 and bins[0.5]["hit_sum"] == 0.0  # argmax は 0 番目、正解は 1 番目


def test_evaluate_dayはML精度とEV検証と保存済みライブ予測を別々に集計する():
    model = FixedModel([0.5, 0.2, 0.09, 0.09, 0.06, 0.06])
    day_races = [
        _race("261229", no=1, order=(1, 2, 3), payouts={"単勝": {(1,): 300}, "2連複": {(1, 2): 300}}),
        _race("261229", no=2, order=(2, 1, 3), payouts={"単勝": {(2,): 400}}),
    ]
    prior = [0.5, 0.15, 0.1, 0.1, 0.08, 0.07]
    odds_map = {("261229", 24, 1): {"2連複": {"1-2": 6.0}}}
    predictions = {
        ("261229", 24, 1): {
            "win_probs": [0.6, 0.1, 0.1, 0.1, 0.05, 0.05],
            "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.6, "odds": 3.0, "ev": 1.8}],
        }
    }
    metric, picks = evaluate_day("261229", model, day_races, np.array(prior), odds_map, predictions)
    assert metric["races"] == 2
    assert metric["win_hit_rate"] == pytest.approx(0.5)
    assert metric["odds_races"] == 1
    assert metric["ev"]["back"] == 1200 and metric["ev"]["cost"] == 400
    assert metric["live_races"] == 1
    assert metric["live"]["back"] == 300 and metric["live"]["cost"] == 100
    assert metric["live_win_hit_rate"] == pytest.approx(1.0)
    assert {row["source"] for row in picks} == {"ev", "live"}
    assert metric["ev_by_kind"]["2連複"] == {"bets": 1, "hits": 1, "cost": 400, "back": 1200}


def test_update_daily_metricsは増分更新し_後から予測が足された日だけ再計算する(tmp_path):
    base_races, _ = simulate(12, 1.0, 1.0)
    days = ["261225", "261226", "261227", "261228", "261229"]
    races = [replace(r, day=days[i % len(days)], venue=24, no=i + 1) for i, r in enumerate(base_races)]
    fit_calls = []

    def fit_model(train):
        fit_calls.append(len(train))
        return FixedModel([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])

    def fit_full_model(train):
        return FixedModel([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])

    now = datetime(2026, 12, 30, 7, 30, tzinfo=JST)
    status1 = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=2,
        min_train_days=2,
        fit_model=fit_model,
        fit_full_model=fit_full_model,
        now=now,
        races=races,
    )
    assert status1["updated_days"] == ["261228", "261229"]
    assert len(fit_calls) == 2

    # 変化がなければ再学習しない
    status2 = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=2,
        min_train_days=2,
        fit_model=fit_model,
        fit_full_model=fit_full_model,
        now=now,
        races=races,
    )
    assert status2["updated_days"] == []
    assert len(fit_calls) == 2

    # 261228 にライブ予測が追加されたらその日だけ再計算する
    target_no = next(r.no for r in races if r.day == "261228")
    save_prediction(
        tmp_path / "predictions",
        "20261228",
        24,
        target_no,
        [0.5, 0.2, 0.1, 0.1, 0.05, 0.05],
        [],
        captured_at="2026-12-28T15:12:00+09:00",
        scheduled_deadline="2026-12-28T15:17:00+09:00",
        page_deadline="15:17",
    )
    status3 = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=2,
        min_train_days=2,
        fit_model=fit_model,
        fit_full_model=fit_full_model,
        now=now,
        races=races,
    )
    assert status3["updated_days"] == ["261228"]
    daily = {row["day"]: row for row in load_jsonl(tmp_path / "metrics/daily.jsonl")}
    assert daily["261228"]["live_races"] == 1
    assert json.loads((tmp_path / "metrics/status.json").read_text())["prediction_races"] == 1


def test_成績にない中止レースのオッズや予測があっても毎回再評価し続けない(tmp_path):
    base_races, _ = simulate(10, 1.0, 1.0)
    days = ["261226", "261227", "261228", "261229"]
    races = [replace(r, day=days[i % len(days)], venue=24, no=i + 1) for i, r in enumerate(base_races)]
    odds_dir = tmp_path / "odds"
    odds_dir.mkdir(parents=True)
    # 成績に存在しない 99R（中止・不成立など）のオッズと予測を置いておく
    (odds_dir / "20261229.jsonl").write_text(
        json.dumps(
            {
                "captured_at": "2026-12-29T15:12:00+09:00",
                "day": "20261229",
                "venue": 24,
                "no": 99,
                "scheduled_deadline": "2026-12-29T15:17:00+09:00",
                "page_deadline": "15:17",
                "odds": {"単勝": {"1": 3.0}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    save_prediction(
        tmp_path / "predictions",
        "20261229",
        24,
        99,
        [0.5, 0.2, 0.1, 0.1, 0.05, 0.05],
        [],
        captured_at="2026-12-29T15:12:00+09:00",
        scheduled_deadline="2026-12-29T15:17:00+09:00",
        page_deadline="15:17",
    )
    fit_calls = []

    def fit_model(train):
        fit_calls.append(len(train))
        return FixedModel([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])

    def fit_full_model(train):
        return FixedModel([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])

    now = datetime(2026, 12, 30, 7, 30, tzinfo=JST)
    status1 = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=2,
        min_train_days=2,
        fit_model=fit_model,
        fit_full_model=fit_full_model,
        now=now,
        races=races,
    )
    assert status1["updated_days"] == ["261228", "261229"]
    status2 = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=2,
        min_train_days=2,
        fit_model=fit_model,
        fit_full_model=fit_full_model,
        now=now,
        races=races,
    )
    assert status2["updated_days"] == []
    assert len(fit_calls) == 2


def test_load_jsonlとload_predictionsはdict以外のJSON行を読み飛ばす(tmp_path):
    jsonl_path = tmp_path / "sample.jsonl"
    jsonl_path.write_text('null\n123\n[1, 2]\n"text"\n{broken\n{"day": "261229"}\n', encoding="utf-8")
    assert load_jsonl(jsonl_path) == [{"day": "261229"}]

    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    valid = {
        "captured_at": "2026-12-29T15:12:00+09:00",
        "day": "20261229",
        "venue": 24,
        "no": 1,
        "scheduled_deadline": "2026-12-29T15:17:00+09:00",
        "page_deadline": "15:17",
        "lead_minutes": 5,
        "win_probs": [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
        "picks": [],
        "notified": False,
    }
    (pred_dir / "20261229.jsonl").write_text(
        f"null\n123\n[]\n{json.dumps(valid)}\n",
        encoding="utf-8",
    )
    assert list(load_predictions(pred_dir)) == [("261229", 24, 1)]


def test_evaluate_dayはフルモデルの指標をblindやEVと独立して記録する():
    blind_model = FixedModel([0.5, 0.2, 0.09, 0.09, 0.06, 0.06])
    full_model = FixedModel([0.1, 0.6, 0.1, 0.1, 0.05, 0.05])
    day_races = [
        _race("261229", no=1, order=(2, 1, 3), payouts={"単勝": {(1,): 300, (2,): 400}}),
        _race("261229", no=2, order=(2, 1, 3), payouts={"単勝": {(2,): 400}}),
    ]
    prior = np.array([0.5, 0.15, 0.1, 0.1, 0.08, 0.07])
    odds_map = {("261229", 24, 1): {"単勝": {"1": 3.0, "2": 4.0}}}
    predictions = {
        ("261229", 24, 1): {
            "win_probs": [0.6, 0.1, 0.1, 0.1, 0.05, 0.05],
            "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.6, "odds": 3.0, "ev": 1.8}],
        }
    }

    metric_blind_only, picks_blind_only = evaluate_day("261229", blind_model, day_races, prior, odds_map, predictions)
    assert "full" not in metric_blind_only

    metric, picks = evaluate_day("261229", blind_model, day_races, prior, odds_map, predictions, full_model=full_model)
    assert picks == picks_blind_only
    for key, value in metric_blind_only.items():
        assert metric[key] == value

    full = metric["full"]
    assert set(full) == {"win_hit_rate", "win_log_loss", "win_brier", "order_log_loss", "calibration"}
    assert metric["win_hit_rate"] == pytest.approx(0.0)
    assert full["win_hit_rate"] == pytest.approx(1.0)
    assert full["win_log_loss"] == pytest.approx(round(float(-np.log(0.6)), 6))
    full_probs = full_model.win(day_races)
    first = np.array([1, 1])
    assert full["win_brier"] == pytest.approx(round(brier_score(full_probs, first), 6))
    assert full["calibration"] == calibration_bins(full_probs, first)
    assert full["order_log_loss"] < metric["order_log_loss"]


def test_update_daily_metricsはfull未記録の既存行を補完し_補完後はスキップする(tmp_path, capsys):
    base_races, _ = simulate(15, 1.0, 1.0)
    days = ["261225", "261226", "261227", "261228", "261229"]
    races = [replace(r, day=days[i % len(days)], venue=24, no=i + 1) for i, r in enumerate(base_races)]
    blind_calls, full_calls = [], []

    def fit_blind(train):
        blind_calls.append(len(train))
        return FixedModel([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])

    def fit_full_stub(train):
        full_calls.append(len(train))
        return FixedModel([0.6, 0.15, 0.1, 0.05, 0.05, 0.05])

    now = datetime(2026, 12, 30, 7, 30, tzinfo=JST)
    # 先に full なしの既存キャッシュを作る（261227〜261229）
    status_old = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=3,
        min_train_days=2,
        fit_model=fit_blind,
        fit_full_model=None,
        now=now,
        races=races,
    )
    assert status_old["updated_days"] == ["261227", "261228", "261229"]
    assert full_calls == []
    daily_old = {row["day"]: row for row in load_jsonl(tmp_path / "metrics/daily.jsonl")}
    assert all("full" not in row for row in daily_old.values())
    capsys.readouterr()

    # lookback_days=1 でも full が欠けた既存行（261227, 261228 含む）を自動で再評価する
    status_backfill = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=1,
        min_train_days=2,
        fit_model=fit_blind,
        fit_full_model=fit_full_stub,
        now=now,
        races=races,
    )
    assert status_backfill["updated_days"] == ["261227", "261228", "261229"]
    assert len(full_calls) == 3
    out = capsys.readouterr().out
    assert "full_ll=" in out
    daily_new = {row["day"]: row for row in load_jsonl(tmp_path / "metrics/daily.jsonl")}
    for day in ("261227", "261228", "261229"):
        assert set(daily_new[day]["full"]) == {
            "win_hit_rate",
            "win_log_loss",
            "win_brier",
            "order_log_loss",
            "calibration",
        }

    # full が埋まった後は再評価しない
    status_again = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=1,
        min_train_days=2,
        fit_model=fit_blind,
        fit_full_model=fit_full_stub,
        now=now,
        races=races,
    )
    assert status_again["updated_days"] == []
    assert len(full_calls) == 3


def test_学習に必要な日数が足りないときは理由を1行出力して終了する(tmp_path, capsys):
    races = [_race("261229", no=1)]
    status = update_daily_metrics(data_dir=tmp_path, min_train_days=30, races=races)
    assert status["updated_days"] == []
    out = capsys.readouterr().out
    assert "need >30 result days (have 1)" in out


def test_daily_CLIはfetchエラーがあれば保存後に非ゼロ終了し_404のみなら正常終了する(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, "DATA", tmp_path)
    monkeypatch.setattr(main, "load", lambda data: [])

    monkeypatch.setattr(
        main,
        "fetch_recent",
        lambda days, data: {"downloaded": [], "missing": ["k261229.lzh"], "errors": []},
    )
    main._run_cli(["daily", "7", "3"])
    assert "daily done:" in capsys.readouterr().out
    assert (tmp_path / "metrics/status.json").exists()

    monkeypatch.setattr(
        main,
        "fetch_recent",
        lambda days, data: {"downloaded": [], "missing": [], "errors": ["b261229.lzh: TimeoutError: timed out"]},
    )
    with pytest.raises(SystemExit) as exc:
        main._run_cli(["daily", "7", "3"])
    assert exc.value.code == 1
    assert "daily done:" in capsys.readouterr().out
    saved = json.loads((tmp_path / "metrics/status.json").read_text())
    assert saved["fetch"]["errors"] == ["b261229.lzh: TimeoutError: timed out"]
