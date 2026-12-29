"""Streamlit ダッシュボードが空データでも評価済みデータでもエラーなく描画できることを確かめる。"""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from zeebra.daily import _write_jsonl

APP_PATH = str(Path(__file__).resolve().parent.parent / "zeebra/dashboard.py")


def test_空のdataディレクトリでもエラーなく描画する(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 4


def test_日次キャッシュと精算明細があればKPIとタブを描画する(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    _write_jsonl(
        metrics_dir / "daily.jsonl",
        [
            {
                "day": "261229",
                "races": 150,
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
                "ev": {"bets": 5, "hits": 2, "cost": 500, "back": 620, "roi": 1.24, "margin": 0.5},
                "ev_by_kind": {"単勝": {"bets": 5, "hits": 2, "cost": 500, "back": 620}},
                "live_races": 10,
                "live_win_log_loss": 1.14,
                "live_win_hit_rate": 0.6,
                "live_brier": 0.56,
                "live": {"bets": 5, "hits": 2, "cost": 500, "back": 620, "roi": 1.24, "margin": 0.5},
                "live_by_kind": {"単勝": {"bets": 5, "hits": 2, "cost": 500, "back": 620}},
            }
        ],
    )
    _write_jsonl(
        metrics_dir / "picks.jsonl",
        [
            {
                "day": "261229",
                "source": "live",
                "venue": 24,
                "no": 1,
                "kind": "単勝",
                "ticket": "1",
                "yen": 100,
                "prob": 0.55,
                "odds": 2.2,
                "ev": 1.21,
                "order": "1-2-3",
                "void": False,
                "hit": True,
                "back": 220,
                "profit": 120,
            }
        ],
    )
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
    metric_values = [m.value for m in at.metric]
    assert "150" in metric_values
    assert "1.1500" in metric_values
    assert "124.0%" in metric_values
