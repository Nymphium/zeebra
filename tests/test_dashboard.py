"""Streamlit ダッシュボードが空データでも評価済みデータでもエラーなく描画できることを確かめる。"""

import importlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from zeebra.daily import _write_jsonl
from zeebra.schedule import JST

APP_PATH = str(Path(__file__).resolve().parent.parent / "zeebra/dashboard.py")


def _sample_daily_row(*, day="261229", races=150, live_bets=5, ev_bets=5, full=None):
    live_summary = (
        {"bets": 5, "hits": 2, "cost": 500, "back": 620, "roi": 1.24, "margin": 1.42}
        if live_bets
        else {"bets": 0, "hits": 0, "cost": 0, "back": 0, "roi": 0.0, "margin": 0.0}
    )
    ev_summary = (
        {"bets": 5, "hits": 2, "cost": 500, "back": 620, "roi": 1.24, "margin": 1.42}
        if ev_bets
        else {"bets": 0, "hits": 0, "cost": 0, "back": 0, "roi": 0.0, "margin": 0.0}
    )
    row = {
        "day": day,
        "races": races,
        "win_hit_rate": 0.56,
        "lane1_hit_rate": 0.53,
        "win_log_loss": 1.15,
        "baseline_log_loss": 1.28,
        "win_brier": 0.58,
        "order_log_loss": 3.45,
        "calibration": [
            {"lo": 0.5, "hi": 0.6, "n": 50, "prob_sum": 27.5, "hit_sum": 28.0},
            {"lo": 0.6, "hi": 0.7, "n": 40, "prob_sum": 26.0, "hit_sum": 25.0},
        ],
        "odds_races": 10,
        "ev": ev_summary,
        "ev_by_kind": {
            "単勝": {
                "bets": ev_summary["bets"],
                "hits": ev_summary["hits"],
                "cost": ev_summary["cost"],
                "back": ev_summary["back"],
            }
        },
        "live_races": 10 if live_bets else 0,
        "live_win_log_loss": 1.14 if live_bets else None,
        "live_win_hit_rate": 0.6 if live_bets else None,
        "live_brier": 0.56 if live_bets else None,
        "live": live_summary,
        "live_by_kind": {
            "単勝": {
                "bets": live_summary["bets"],
                "hits": live_summary["hits"],
                "cost": live_summary["cost"],
                "back": live_summary["back"],
            }
        },
    }
    if full is not None:
        row["full"] = full
    return row


def _sample_full_metrics():
    return {
        "win_hit_rate": 0.61,
        "win_log_loss": 1.08,
        "win_brier": 0.54,
        "order_log_loss": 3.28,
        "calibration": [
            {"lo": 0.5, "hi": 0.6, "n": 40, "prob_sum": 22.0, "hit_sum": 24.0},
            {"lo": 0.6, "hi": 0.7, "n": 60, "prob_sum": 39.0, "hit_sum": 38.0},
        ],
    }


def _sample_picks(source="live"):
    outcomes = [
        (1, True, 2.2, 220, 120),
        (2, True, 4.0, 400, 300),
        (3, False, 3.0, 0, -100),
        (4, False, 2.5, 0, -100),
        (5, False, 2.8, 0, -100),
    ]
    return [
        {
            "day": "261229",
            "source": source,
            "venue": 24,
            "no": no,
            "kind": "単勝",
            "ticket": "1",
            "yen": 100,
            "prob": 0.55,
            "odds": odds,
            "ev": round(0.55 * odds, 2),
            "order": "1-2-3" if hit else "2-1-3",
            "void": False,
            "hit": hit,
            "back": back,
            "profit": profit,
        }
        for no, hit, odds, back, profit in outcomes
    ]


def test_dashboardをimportしても副作用がない():
    mod = importlib.import_module("zeebra.dashboard")
    assert callable(mod.main)


def test_空のdataディレクトリでもエラーなく描画する(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 4


def test_日次キャッシュと精算明細があればKPIとタブを描画する(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    _write_jsonl(metrics_dir / "daily.jsonl", [_sample_daily_row()])
    _write_jsonl(metrics_dir / "picks.jsonl", _sample_picks("live") + _sample_picks("ev"))
    (metrics_dir / "status.json").write_text(
        json.dumps(
            {
                "last_sync_at": "2026-12-30T07:30:00+09:00",
                "total_result_days": 368,
                "latest_result_day": "261229",
                "evaluated_days": 1,
                "odds_races": 10,
                "prediction_races": 10,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    metrics_by_label = {m.label: m for m in at.metric}
    assert metrics_by_label["対象レース"].value == "150"
    assert metrics_by_label["1着 log-loss"].value == "1.1500"
    assert metrics_by_label["回収率"].value == "124.0%"
    assert metrics_by_label["回収率"].delta == "±142.2% (95%幅)"
    gray = metrics_by_label["回収率"].proto.MetricColor.GRAY
    assert metrics_by_label["回収率"].color == gray
    assert metrics_by_label["的中数"].color == gray
    assert not at.warning

    # Tab 2 ライブ精度表と Tab 4 日次一覧で的中率が % 表示されている
    live_tables = [d.value for d in at.dataframe if "突合R" in d.value.columns]
    assert live_tables and live_tables[0]["的中率"].iloc[0] == "60.0%"
    ops_tables = [d.value for d in at.dataframe if "1着的中率" in d.value.columns]
    assert ops_tables and ops_tables[0]["1着的中率"].iloc[0] == "56.0%"


def test_当日モニタは当日JSONLだけを読み壊れた過去JSONLを無視する(tmp_path, monkeypatch):
    today = datetime.now(JST).strftime("%Y%m%d")
    day_iso = f"{today[:4]}-{today[4:6]}-{today[6:8]}"

    odds_dir = tmp_path / "odds"
    preds_dir = tmp_path / "predictions"
    odds_dir.mkdir(parents=True)
    preds_dir.mkdir(parents=True)

    # 過去日の壊れた JSONL（バイナリ/不正 JSON）があっても当日モニタは影響を受けない
    (odds_dir / "20260101.jsonl").write_bytes(b"\xff\xfe{not json\n")
    (preds_dir / "20260101.jsonl").write_bytes(b"\xff\xfe{not json\n")

    # 当日 JSONL には通知対象の1R、締切後の1R（除外対象）、非辞書行を混ぜる
    valid_odds = {
        "captured_at": f"{day_iso}T10:25:00+09:00",
        "day": today,
        "venue": 24,
        "no": 1,
        "odds": {"単勝": {"1": 2.2}},
        "scheduled_deadline": f"{day_iso}T10:30:00+09:00",
        "page_deadline": "10:30",
    }
    late_odds = {
        "captured_at": f"{day_iso}T11:05:00+09:00",
        "day": today,
        "venue": 24,
        "no": 2,
        "odds": {"単勝": {"1": 1.8}},
        "scheduled_deadline": f"{day_iso}T11:00:00+09:00",
        "page_deadline": "11:00",
    }
    (odds_dir / f"{today}.jsonl").write_text(
        "\n".join([json.dumps(valid_odds), json.dumps(late_odds), "123", "{bad"]) + "\n",
        encoding="utf-8",
    )

    valid_pred = {
        "captured_at": f"{day_iso}T10:25:00+09:00",
        "day": today,
        "venue": 24,
        "no": 1,
        "scheduled_deadline": f"{day_iso}T10:30:00+09:00",
        "page_deadline": None,
        "lead_minutes": 5,
        "win_probs": [0.55, 0.15, 0.10, 0.08, 0.07, 0.05],
        "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.55, "odds": 2.2, "ev": 1.21}],
        "notified": True,
    }
    late_pred = {
        "captured_at": f"{day_iso}T11:05:00+09:00",
        "day": today,
        "venue": 24,
        "no": 2,
        "scheduled_deadline": f"{day_iso}T11:00:00+09:00",
        "page_deadline": "11:00",
        "lead_minutes": 5,
        "win_probs": [0.55, 0.15, 0.10, 0.08, 0.07, 0.05],
        "picks": [],
        "notified": False,
    }
    (preds_dir / f"{today}.jsonl").write_text(
        "\n".join([json.dumps(valid_pred), json.dumps(late_pred), '["not-a-dict"]']) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception

    metrics_by_label = {m.label: m for m in at.metric}
    assert metrics_by_label["オッズ記録済"].value == "1 R"

    # EV候補一覧では page_deadline が欠損しても scheduled_deadline から締切時刻を補完する
    pick_tables = [d.value for d in at.dataframe if "EV" in d.value.columns]
    assert pick_tables and len(pick_tables[0]) == 1
    assert pick_tables[0]["締切"].iloc[0] == "10:30"

    # 通知対象外が除外されたことがキャプションに出る
    assert any("除外" in c.value for c in at.caption)


def test_壊れた番組表lzhでもクラッシュせず警告を出して全タブを描画する(tmp_path, monkeypatch):
    today = datetime.now(JST).strftime("%Y%m%d")
    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"corrupt-lzh-data")
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 4
    assert any("番組表" in w.value for w in at.warning)


def test_picksがdailyより少ないときは警告し0パーセント幅を出さない(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    _write_jsonl(metrics_dir / "daily.jsonl", [_sample_daily_row()])
    _write_jsonl(metrics_dir / "picks.jsonl", _sample_picks("live")[:1])
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    metrics_by_label = {m.label: m for m in at.metric}
    assert "±0.0%" not in (metrics_by_label["回収率"].delta or "")
    assert any("picks.jsonl" in w.value for w in at.warning)


def test_ライブ買い目がなくEV買い目があるときは日次再学習検証を既定選択する(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    _write_jsonl(metrics_dir / "daily.jsonl", [_sample_daily_row(live_bets=0, ev_bets=5)])
    _write_jsonl(metrics_dir / "picks.jsonl", _sample_picks("ev"))
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    radios = {r.label: r for r in at.radio}
    assert radios["検証ソース"].value.startswith("日次再学習検証")


def test_fullモデルありと混在行でラジオ切替と日次一覧fullLL列を描画する(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    rows = [
        _sample_daily_row(day="261228", races=100, live_bets=0, ev_bets=0, full=None),
        _sample_daily_row(day="261229", races=150, live_bets=0, ev_bets=0, full=_sample_full_metrics()),
    ]
    _write_jsonl(metrics_dir / "daily.jsonl", rows)
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception

    # 既定は blind: 全2日 (250R) が対象、Tab 4 に full LL 列が出る
    metrics_by_label = {m.label: m for m in at.metric}
    assert metrics_by_label["対象レース"].value == "250"
    assert metrics_by_label["1着 log-loss"].value == "1.1500"
    assert metrics_by_label["1着的中率"].value == "56.0%"
    ops_tables = [d.value for d in at.dataframe if "1着的中率" in d.value.columns]
    assert ops_tables and "full LL" in ops_tables[0].columns
    assert ops_tables[0]["full LL"].iloc[0] == pytest.approx(1.08)
    assert pd.isna(ops_tables[0]["full LL"].iloc[1])

    # full に切り替えると full を持つ日 (150R) のみに絞られ、full KPI と blind 差が表示される
    model_radio = next(r for r in at.radio if r.label == "評価モデル")
    model_radio.set_value("full（展示・風波あり）").run(timeout=15)
    assert not at.exception
    metrics_by_label = {m.label: m for m in at.metric}
    assert metrics_by_label["対象レース"].value == "150"
    assert metrics_by_label["1着 log-loss"].value == "1.0800"
    assert metrics_by_label["1着的中率"].value == "61.0%"
    assert metrics_by_label["Brier score"].value == "0.5400"
    assert metrics_by_label["3連単 log-loss"].value == "3.2800"
    assert any("vs blind" in c.value and "-0.0700" in c.value for c in at.caption)


def test_fullモデル未記録のときにfullを選ぶと案内を表示しfullLL列を出さない(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    _write_jsonl(metrics_dir / "daily.jsonl", [_sample_daily_row(live_bets=0, ev_bets=0, full=None)])
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception

    ops_tables = [d.value for d in at.dataframe if "1着的中率" in d.value.columns]
    assert ops_tables and "full LL" not in ops_tables[0].columns

    model_radio = next(r for r in at.radio if r.label == "評価モデル")
    model_radio.set_value("full（展示・風波あり）").run(timeout=15)
    assert not at.exception
    assert any("full モデルの評価データがありません" in i.value for i in at.info)


def test_キャリブレーション集計はkeyでblindとfullを切り替えられる():
    from zeebra.dashboard import _aggregate_calibration

    rows = [
        _sample_daily_row(day="261227", full=None),
        _sample_daily_row(day="261228", full=_sample_full_metrics()),
        _sample_daily_row(day="261229", full=_sample_full_metrics()),
    ]
    blind_cal = _aggregate_calibration(rows)
    full_cal = _aggregate_calibration(rows, key="full")
    assert blind_cal.loc[blind_cal["帯"] == "50〜60%", "件数"].iloc[0] == 150
    assert full_cal.loc[full_cal["帯"] == "50〜60%", "件数"].iloc[0] == 80
    assert full_cal.loc[full_cal["帯"] == "50〜60%", "実際的中率"].iloc[0] == pytest.approx(0.6)


def test_レース数重み付き移動平均は日付間隔とレース数を反映する():
    from zeebra.dashboard import _weighted_rolling_mean

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-10"]),
            "races": [100, 50, 100],
            "win_log_loss": [1.10, 1.40, 1.20],
        }
    )
    ma = _weighted_rolling_mean(df, "win_log_loss", 7).to_list()
    assert ma[0] == pytest.approx(1.10)
    # (100 * 1.10 + 50 * 1.40) / 150 = 1.20
    assert ma[1] == pytest.approx(1.20)
    # 12/10 の直近7日窓には 12/01・12/02 は入らない
    assert ma[2] == pytest.approx(1.20)
