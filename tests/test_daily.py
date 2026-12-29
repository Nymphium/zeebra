"""日次取得・ML精度指標・増分評価キャッシュを確かめる。"""

import io
import json
import urllib.error
from datetime import date, datetime

import numpy as np
import pytest
from test_model import simulate

from zeebra.daily import brier_score, calibration_bins, evaluate_day, fetch_recent, load_jsonl, update_daily_metrics
from zeebra.predictions import save_prediction
from zeebra.races import Race
from zeebra.schedule import JST
from zeebra.tickets import order_probs


class _FixedModel:
    def __init__(self, probs):
        self._probs = np.array([probs], dtype=float)

    def win(self, races):
        return np.repeat(self._probs, len(races), axis=0)

    def orders(self, races):
        return order_probs(self.win(races))


def _race(day, no=1, venue=24, order=(1, 2, 3), payouts=None):
    racers = tuple((1, 5.0, 30.0, 5.0, 30.0, 33.0, 33.0) for _ in range(6))
    return Race(day, venue, no, racers, (6.8,) * 6, 2, 2, order, frozenset(), payouts or {})


def test_fetch_recentは404と通信エラーをスキップして取得を続ける(tmp_path):
    requested = []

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

    result = fetch_recent(2, data_dir=tmp_path, today=date(2026, 12, 30), opener=fake_open, sleep=lambda _: None)
    assert requested == ["k261229.lzh", "b261229.lzh", "k261228.lzh", "b261228.lzh"]
    assert result["downloaded"] == ["k261228.lzh", "b261228.lzh"]
    assert result["missing"] == ["k261229.lzh"]
    assert len(result["errors"]) == 1
    assert not (tmp_path / "k261229.lzh").exists()
    assert (tmp_path / "k261228.lzh").read_bytes() == b"lzh-bytes"


def test_Brierスコアとキャリブレーションの集計が正確である():
    import numpy as np

    probs = np.array([[0.8, 0.1, 0.05, 0.05, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
    hit = np.array([0, 1])
    # 1行目: (0.2)^2 + 0.1^2 + 0.05^2 + 0.05^2 = 0.055 / 2行目: 0.5^2 + 0.5^2 = 0.5
    assert brier_score(probs, hit) == pytest.approx((0.055 + 0.5) / 2)
    bins = {b["lo"]: b for b in calibration_bins(probs, hit)}
    assert bins[0.8]["n"] == 1 and bins[0.8]["hit_sum"] == 1.0
    assert bins[0.5]["n"] == 1 and bins[0.5]["hit_sum"] == 0.0  # argmax は 0 番目、正解は 1 番目


def test_evaluate_dayはML精度とEV検証と保存済みライブ予測を別々に集計する():
    model = _FixedModel([0.5, 0.2, 0.09, 0.09, 0.06, 0.06])
    day_races = [
        _race("261229", no=1, order=(1, 2, 3), payouts={"単勝": {(1,): 300}}),
        _race("261229", no=2, order=(2, 1, 3), payouts={"単勝": {(2,): 400}}),
    ]
    prior = [0.5, 0.15, 0.1, 0.1, 0.08, 0.07]
    import numpy as np

    odds_map = {("261229", 24, 1): {"単勝": {"1": 3.0}}}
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
    assert metric["ev"]["back"] == 300 and metric["ev"]["cost"] == 100
    assert metric["live_races"] == 1
    assert metric["live"]["back"] == 300 and metric["live"]["cost"] == 100
    assert metric["live_win_hit_rate"] == pytest.approx(1.0)
    assert {row["source"] for row in picks} == {"ev", "live"}
    assert metric["ev_by_kind"]["単勝"] == {"bets": 1, "hits": 1, "cost": 100, "back": 300}


def test_update_daily_metricsは増分更新し_後から予測が足された日だけ再計算する(tmp_path):
    from dataclasses import replace

    base_races, _ = simulate(12, 1.0, 1.0)
    days = ["261225", "261226", "261227", "261228", "261229"]
    races = [replace(r, day=days[i % len(days)], venue=24, no=i + 1) for i, r in enumerate(base_races)]
    fit_calls = []

    def fit_model(train):
        fit_calls.append(len(train))
        return _FixedModel([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])

    now = datetime(2026, 12, 30, 7, 30, tzinfo=JST)
    status1 = update_daily_metrics(
        data_dir=tmp_path,
        lookback_days=2,
        min_train_days=2,
        fit_model=fit_model,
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
        now=now,
        races=races,
    )
    assert status3["updated_days"] == ["261228"]
    daily = {row["day"]: row for row in load_jsonl(tmp_path / "metrics/daily.jsonl")}
    assert daily["261228"]["live_races"] == 1
    assert json.loads((tmp_path / "metrics/status.json").read_text())["prediction_races"] == 1
