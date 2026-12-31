"""Streamlit ダッシュボードが空データでも評価済みデータでもエラーなく描画できることを確かめる。"""

import importlib
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from zeebra.daily import _write_jsonl
from zeebra.dashboard import _daily_dataframe, _with_provisional
from zeebra.predictions import save_prediction
from zeebra.schedule import JST
from zeebra.venue_info import MeetingInfo, RaceDetail

APP_PATH = str(Path(__file__).resolve().parent.parent / "zeebra/dashboard.py")


@pytest.fixture(autouse=True)
def _offline_dashboard(monkeypatch):
    monkeypatch.setenv("ZEEBRA_DISABLE_WEATHER", "1")
    st.cache_data.clear()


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


def test_タイトルより前に日本時間の時計を描画する(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    elements = list(at.main.children.values())
    types = [e.type for e in elements]
    clock = elements[types.index("html")]
    assert 'id="zeebra-clock"' in clock.proto.body
    assert "JST" in clock.proto.body
    # ブラウザ側の無害化が生の SVG を消す
    assert "<svg" not in clock.proto.body
    assert types.index("html") < types.index("title")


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

    # 件数は全日のファイルから数えるので、読めないファイルがあれば古い値を出さずに読取不可にする
    assert metrics_by_label["オッズ記録済R"].value == "読取不可"
    assert metrics_by_label["ライブ予測記録済R"].value == "読取不可"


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


def test_本日の開催場とこれからのレースと天候とレース名を描画する(tmp_path, monkeypatch):
    now = datetime.now(JST)
    today = now.strftime("%Y%m%d")
    d1 = now + timedelta(minutes=20)
    d2 = now + timedelta(minutes=45)
    d3 = now + timedelta(minutes=70)

    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"placeholder")
    odds_dir = tmp_path / "odds"
    preds_dir = tmp_path / "predictions"
    odds_dir.mkdir(parents=True)
    preds_dir.mkdir(parents=True)

    captured_iso = (now - timedelta(minutes=1)).isoformat(timespec="seconds")
    recorded_odds = {
        "captured_at": captured_iso,
        "day": today,
        "venue": 23,
        "no": 1,
        "odds": {"単勝": {"1": 2.1}},
        "scheduled_deadline": d1.isoformat(timespec="seconds"),
        "page_deadline": None,
    }
    (odds_dir / f"{today}.jsonl").write_text(json.dumps(recorded_odds) + "\n", encoding="utf-8")

    recorded_pred = {
        "captured_at": captured_iso,
        "day": today,
        "venue": 23,
        "no": 1,
        "scheduled_deadline": d1.isoformat(timespec="seconds"),
        "page_deadline": None,
        "lead_minutes": 5,
        "win_probs": [0.58, 0.14, 0.10, 0.08, 0.06, 0.04],
        "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.58, "odds": 2.1, "ev": 1.22}],
        "notified": True,
    }
    (preds_dir / f"{today}.jsonl").write_text(json.dumps(recorded_pred) + "\n", encoding="utf-8")

    meetings = {
        23: MeetingInfo(venue=23, title="第67回佐賀県選手権 唐津ぴ~ぷる杯", day_label="第2日"),
        24: MeetingInfo(venue=24, title="年末感謝競走", day_label="第6日"),
    }
    race_details = [
        RaceDetail(day=today, venue=23, no=1, title="朝1戦", deadline=d1),
        RaceDetail(day=today, venue=23, no=2, title="予選特賞", deadline=d2),
        RaceDetail(day=today, venue=24, no=1, title="一般戦", deadline=d3),
    ]

    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("ZEEBRA_DISABLE_WEATHER", raising=False)
    monkeypatch.setattr("zeebra.races._extract", lambda _path: "dummy-program")
    monkeypatch.setattr("zeebra.venue_info.parse_meetings", lambda _text, _day: (meetings, race_details))
    monkeypatch.setattr(
        "zeebra.venue_info.fetch_weather",
        lambda venues: (
            {
                23: {
                    "temp_c": 14.5,
                    "weather_code": 0,
                    "icon": "☀️",
                    "label": "快晴",
                    "wind_ms": 3.2,
                    "wind_dir": "北西",
                }
            }
            if 23 in venues
            else {}
        ),
    )

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception

    metrics_by_label = {m.label: m for m in at.metric}
    assert metrics_by_label["当日予定"].value == "3 R"
    assert metrics_by_label["残り予定"].value == "2 R"
    assert "次の締切" not in metrics_by_label
    next_html = next(e.proto.body for e in at.get("html") if "次の締切" in e.proto.body)
    assert d1.strftime("%H:%M") in next_html
    assert 'href="#venue-23">23 唐津 1R 朝1戦</a>' in next_html

    markdowns = [m.value for m in at.markdown]
    captions = [c.value for c in at.caption]
    subheaders = [s.value for s in at.subheader]

    assert "本日の開催場" in subheaders
    assert "本日のレース一覧" in subheaders
    assert any('data-role="timeline-scale"' in m for m in markdowns)
    karatsu_cards = [m for m in markdowns if "23 唐津（佐賀県） / 第2日" in m]
    omura_cards = [m for m in markdowns if "24 大村（長崎県） / 第6日" in m]
    assert len(karatsu_cards) == 1
    assert len(omura_cards) == 1

    karatsu_card = karatsu_cards[0]
    assert 'id="venue-23"' in karatsu_card
    assert 'title="第67回佐賀県選手権 唐津ぴ~ぷる杯"' in karatsu_card
    assert "font-weight: 700" in karatsu_card
    assert "white-space: nowrap; overflow: hidden; text-overflow: ellipsis" in karatsu_card
    assert "font-weight: 400" in karatsu_card
    assert "1/2 R" in karatsu_card
    assert f"{d1.strftime('%H:%M')}〜{d2.strftime('%H:%M')}" in karatsu_card
    assert "☀️ 快晴  14.5℃  風 北西 3.2m/s" in karatsu_card
    assert "🔥" in karatsu_card
    assert 'data-role="timeline-bar"' in karatsu_card

    omura_card = omura_cards[0]
    assert 'title="年末感謝競走"' in omura_card
    assert "0/1 R" in omura_card
    assert "天候: 取得不可" in omura_card
    assert "🔥" not in omura_card
    assert 'data-role="timeline-bar"' in omura_card

    assert not at.help
    assert all("DeltaGenerator" not in text for text in markdowns + captions + [t.value for t in at.text])

    race_elements = [d for d in at.dataframe if "注目EV" in d.value.columns]
    assert race_elements
    race_el = race_elements[0]
    assert list(race_el.proto.selection_mode) == [race_el.proto.SelectionMode.SINGLE_ROW]
    assert list(race_el.value.columns) == ["締切", "場", "R", "状態", "レース名", "注目EV"]
    race_cols = json.loads(race_el.proto.columns)
    assert race_cols["締切"]["width"] == 62
    assert race_cols["場"]["width"] == 96
    assert race_cols["R"]["width"] == 44
    assert race_cols["状態"]["width"] == 56
    assert race_cols["レース名"]["width"] == "large"
    assert race_cols["注目EV"]["width"] == "medium"
    assert race_el.value["レース名"].to_list() == ["朝1戦", "予選特賞", "一般戦"]
    assert race_el.value["状態"].to_list() == ["記録済", "予定", "予定"]
    assert race_el.value["注目EV"].to_list() == ["🔥🔥 1.22 (1点)", "-", "-"]

    pick_tables = [d.value for d in at.dataframe if "EV" in d.value.columns]
    assert pick_tables and pick_tables[0]["レース名"].iloc[0] == "朝1戦"


def test_次の締切のHTMLは判定状況とカードへのリンクを出し番組表の文字をエスケープする():
    from zeebra.dashboard import _next_deadline_html

    base = {"race_title": "予選特賞", "recorded": False, "picks": [], "ev_label": "-"}
    rows = [
        base | {"venue": 23, "no": 8, "deadline_str": "13:41"},
        base
        | {
            "venue": 24,
            "no": 2,
            "deadline_str": "13:45",
            "recorded": True,
            "picks": [{}],
            "ev_label": "🔥🔥 1.52 (1点)",
        },
        base | {"venue": 22, "no": 3, "deadline_str": "13:50", "recorded": True, "race_title": "<b>x</b>"},
    ]

    shown = _next_deadline_html(rows, {23, 22})

    expected = [
        "13:41",
        'href="#venue-23">23 唐津 8R 予選特賞</a>',
        "判定前",
        "13:45",
        "24 大村 2R 予選特賞",
        "🔥🔥 1.52 (1点)",
        "13:50",
        'href="#venue-22">22 福岡 3R &lt;b&gt;x&lt;/b&gt;</a>',
        "見送り",
    ]
    positions = [shown.index(text) for text in expected]
    assert positions == sorted(positions)
    assert 'href="#venue-24"' not in shown
    assert shown.count("display: grid") == 1
    assert shown.count("text-align: right") == 3
    assert "<b>" not in shown
    assert "なし" in _next_deadline_html([], {23})


def test_次の締切は終了していないレースを締切順に3件出し残りがなければなし(tmp_path, monkeypatch):
    now = datetime.now(JST)
    today = now.strftime("%Y%m%d")
    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"placeholder")
    pred = {
        "captured_at": now.isoformat(timespec="seconds"),
        "day": today,
        "venue": 23,
        "no": 1,
        "scheduled_deadline": (now + timedelta(minutes=3)).isoformat(timespec="seconds"),
        "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.58, "odds": 2.1, "ev": 1.22}],
    }
    _write_jsonl(tmp_path / "predictions" / f"{today}.jsonl", [pred])
    races = [
        RaceDetail(day=today, venue=23, no=no, title=f"{no}戦目", deadline=now + timedelta(minutes=minutes))
        for no, minutes in ((1, 3), (2, 30), (3, 40), (4, 50))
    ]
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("zeebra.races._extract", lambda _path: "dummy-program")
    monkeypatch.setattr("zeebra.venue_info.parse_meetings", lambda _text, _day: ({}, races))

    def next_html():
        at = AppTest.from_file(APP_PATH).run(timeout=15)
        assert not at.exception
        return next(e.proto.body for e in at.get("html") if "次の締切" in e.proto.body)

    shown = next_html()
    assert all(f"23 唐津 {no}R {no}戦目" in shown for no in (1, 2, 3))
    assert "4戦目" not in shown
    assert "🔥🔥 1.22 (1点)" in shown

    (tmp_path / f"b{today[2:]}.lzh").unlink()
    (tmp_path / "predictions" / f"{today}.jsonl").unlink()
    st.cache_data.clear()
    assert "なし" in next_html()


def test_実形式の番組表テキストから開催情報とレース名を読み込み天候無効時はHTTPを呼ばない(tmp_path, monkeypatch):
    today = datetime.now(JST).strftime("%Y%m%d")
    day_iso = f"{today[:4]}-{today[4:6]}-{today[6:8]}"

    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"placeholder")
    preds_dir = tmp_path / "predictions"
    preds_dir.mkdir(parents=True)
    pred = {
        "captured_at": f"{day_iso}T08:38:00+09:00",
        "day": today,
        "venue": 23,
        "no": 1,
        "scheduled_deadline": f"{day_iso}T08:43:00+09:00",
        "page_deadline": "08:43",
        "lead_minutes": 5,
        "win_probs": [0.55, 0.15, 0.10, 0.08, 0.07, 0.05],
        "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.55, "odds": 2.2, "ev": 1.21}],
        "notified": True,
    }
    (preds_dir / f"{today}.jsonl").write_text(json.dumps(pred) + "\n", encoding="utf-8")

    program_text = (
        "STARTB\n"
        "23BBGN\n"
        "ボートレース唐　津   １２月３０日  第６７回佐賀県選手権　唐津ぴ～ぷる杯  第　２日\n"
        "\n"
        "                            ＊＊＊　番組表　＊＊＊\n"
        "\n"
        "          第６７回佐賀県選手権　唐津ぴ～ぷる杯\n"
        "\n"
        "   第　２日          ２０２６年１２月３０日                  ボートレース唐　津\n"
        "\n"
        "　１Ｒ  朝１戦　　　　        Ｈ１８００ｍ  電話投票締切予定０８：４３ \n"
        "　２Ｒ  予選特賞　　　        Ｈ１８００ｍ  電話投票締切予定０９：１５ \n"
        "23BEND\n"
    )

    def _forbid_fetch(_venues):
        raise AssertionError("ZEEBRA_DISABLE_WEATHER=1 must skip fetch_weather")

    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("zeebra.races._extract", lambda _path: program_text)
    monkeypatch.setattr("zeebra.venue_info.fetch_weather", _forbid_fetch)

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception

    markdowns = [m.value for m in at.markdown]
    assert any("23 唐津（佐賀県）" in m for m in markdowns)
    assert any("第67回佐賀県選手権" in m for m in markdowns)
    assert any("天候: 取得不可" in m for m in markdowns)
    assert not at.help
    assert all("DeltaGenerator" not in text for text in markdowns + [c.value for c in at.caption])

    pick_tables = [d.value for d in at.dataframe if "EV" in d.value.columns]
    assert pick_tables and pick_tables[0]["レース名"].iloc[0] == "朝1戦"


def test_当日レース行構築は予定を上・終了を下で時系列ソートし遅延締切とアツさ判定を反映する():
    from zeebra.dashboard import _build_today_race_rows

    day = "20261230"
    day_short = "261230"
    now = datetime(2026, 12, 30, 11, 0, tzinfo=JST)
    meetings = {
        23: MeetingInfo(venue=23, title="唐津杯", day_label="第2日"),
        24: MeetingInfo(venue=24, title="大村杯", day_label="最終日"),
    }
    race_details = [
        # 終了済み（通常）
        RaceDetail(day=day, venue=23, no=1, title="終了1R", deadline=datetime(2026, 12, 30, 10, 0, tzinfo=JST)),
        # 終了済み（番組表どおり）
        RaceDetail(day=day, venue=24, no=1, title="終了2R", deadline=datetime(2026, 12, 30, 10, 30, tzinfo=JST)),
        # 番組表では 10:55 で過去だが page_deadline 遅延 11:10 なので予定のまま残る
        RaceDetail(day=day, venue=23, no=2, title="遅延R", deadline=datetime(2026, 12, 30, 10, 55, tzinfo=JST)),
        # これからの通常レース
        RaceDetail(day=day, venue=24, no=2, title="予定通常R", deadline=datetime(2026, 12, 30, 11, 30, tzinfo=JST)),
        # これからのアツいレース（EV 1.12 -> hot）
        RaceDetail(day=day, venue=23, no=3, title="予定hotR", deadline=datetime(2026, 12, 30, 11, 5, tzinfo=JST)),
        # これからの激アツレース（EV 1.25 -> super）
        RaceDetail(day=day, venue=24, no=3, title="予定superR", deadline=datetime(2026, 12, 30, 11, 20, tzinfo=JST)),
    ]
    odds_today = {
        (day_short, 23, 2): {"day": day, "venue": 23, "no": 2, "page_deadline": "11:10", "odds": {}},
        (day_short, 23, 3): {"day": day, "venue": 23, "no": 3, "page_deadline": "11:05", "odds": {}},
        (day_short, 24, 3): {"day": day, "venue": 24, "no": 3, "page_deadline": None, "odds": {}},
    }
    preds_today = {
        (day_short, 23, 2): {
            "day": day,
            "venue": 23,
            "no": 2,
            "page_deadline": "11:10",
            "picks": [],
            "win_probs": [0.4, 0.2, 0.15, 0.1, 0.08, 0.07],
            "notified": False,
        },
        (day_short, 23, 3): {
            "day": day,
            "venue": 23,
            "no": 3,
            "page_deadline": "11:05",
            "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.4, "odds": 2.8, "ev": 1.12}],
            "win_probs": [0.4, 0.2, 0.15, 0.1, 0.08, 0.07],
            "notified": True,
        },
        (day_short, 24, 3): {
            "day": day,
            "venue": 24,
            "no": 3,
            "page_deadline": None,
            "picks": [
                {"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.5, "odds": 2.5, "ev": 1.25},
                {"kind": "2連単", "ticket": "1-2", "yen": 100, "prob": 0.2, "odds": 5.5, "ev": 1.10},
            ],
            "win_probs": [0.5, 0.2, 0.1, 0.08, 0.07, 0.05],
            "notified": True,
        },
    }

    rows = _build_today_race_rows(race_details, meetings, odds_today, preds_today, now)

    # 予定が先（11:05, 11:10, 11:20, 11:30）、終了が下（10:00, 10:30）
    assert [r["race_title"] for r in rows] == ["予定hotR", "遅延R", "予定superR", "予定通常R", "終了1R", "終了2R"]
    assert [r["finished"] for r in rows] == [False, False, False, False, True, True]
    assert [r["deadline_str"] for r in rows] == ["11:05", "11:10", "11:20", "11:30", "10:00", "10:30"]
    assert [r["status_label"] for r in rows] == ["記録済", "記録済", "記録済", "予定", "終了", "終了"]
    assert [r["hot_level"] for r in rows] == ["hot", "", "super", "", "", ""]
    assert rows[0]["ev_label"] == "🔥 1.12 (1点)"
    assert rows[1]["ev_label"] == "-"
    assert rows[2]["ev_label"] == "🔥🔥 1.25 (2点)"
    assert rows[0]["meeting_title"] == "唐津杯"


def test_当日レース行構築は番組表にない記録済みレースも含め12件超を打ち切らない():
    from zeebra.dashboard import _build_today_race_rows

    day = "20261230"
    now = datetime(2026, 12, 30, 9, 0, tzinfo=JST)
    race_details = [
        RaceDetail(day=day, venue=23, no=i, title=f"第{i}R", deadline=now + timedelta(minutes=15 * i))
        for i in range(1, 16)
    ]
    preds_today = {
        ("261230", 24, 1): {
            "day": day,
            "venue": 24,
            "no": 1,
            "scheduled_deadline": "2026-12-30T10:00:00+09:00",
            "page_deadline": None,
            "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.5, "odds": 2.4, "ev": 1.20}],
            "win_probs": [0.5, 0.2, 0.1, 0.08, 0.07, 0.05],
            "notified": True,
        }
    }

    rows = _build_today_race_rows(race_details, {}, {}, preds_today, now)
    assert len(rows) == 16
    extra = next(r for r in rows if r["venue"] == 24 and r["no"] == 1)
    assert extra["deadline_str"] == "10:00"
    assert extra["hot_level"] == "super"
    assert extra["status_label"] == "記録済"


def test_当日レーススタイルは終了をグレーアウトし予定のアツいレースだけハイライトする():
    from zeebra.dashboard import _STYLE_FINISHED, _STYLE_HOT, _STYLE_HOT_SUPER, _style_today_races

    display_df = pd.DataFrame(
        [
            {"締切": "11:05", "場": "23 唐津", "R": 1, "レース名": "通常", "状態": "予定", "注目EV": "-"},
            {"締切": "11:10", "場": "23 唐津", "R": 2, "レース名": "hot", "状態": "記録済", "注目EV": "🔥 1.12 (1点)"},
            {
                "締切": "11:20",
                "場": "23 唐津",
                "R": 3,
                "レース名": "super",
                "状態": "記録済",
                "注目EV": "🔥🔥 1.25 (1点)",
            },
            {
                "締切": "10:00",
                "場": "23 唐津",
                "R": 4,
                "レース名": "終了hot",
                "状態": "終了",
                "注目EV": "🔥🔥 1.30 (1点)",
            },
            {"締切": "10:30", "場": "23 唐津", "R": 5, "レース名": "終了通常", "状態": "終了", "注目EV": "-"},
        ]
    )
    meta_df = pd.DataFrame(
        [
            {"finished": False, "hot_level": ""},
            {"finished": False, "hot_level": "hot"},
            {"finished": False, "hot_level": "super"},
            {"finished": True, "hot_level": "super"},
            {"finished": True, "hot_level": ""},
        ]
    )

    styled = _style_today_races(display_df, meta_df)
    ctx = styled._compute().ctx

    def _row_css(row_idx):
        return "; ".join(f"{k}: {v}" for k, v in ctx.get((row_idx, 0), []))

    # 通常予定行にはスタイルを付けない（ライト・ダーク両対応）
    assert _row_css(0) == ""
    # 予定の hot / super 行に暖色ハイライトが付く
    assert _row_css(1) == _STYLE_HOT
    assert _row_css(2) == _STYLE_HOT_SUPER
    # 終了行はアツいレースでもグレーアウトを優先する
    assert _row_css(3) == _STYLE_FINISHED
    assert _row_css(4) == _STYLE_FINISHED


def test_当日レース一覧は終了を下に並べてフィルタと終了開催場のミュートを描画する(tmp_path, monkeypatch):
    now = datetime.now(JST)
    today = now.strftime("%Y%m%d")
    past_deadline = now - timedelta(minutes=30)
    future_hot = now + timedelta(minutes=25)
    future_normal = now + timedelta(minutes=50)

    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"placeholder")
    preds_dir = tmp_path / "predictions"
    preds_dir.mkdir(parents=True)
    captured_iso = (now - timedelta(minutes=2)).isoformat(timespec="seconds")
    pred_hot = {
        "captured_at": captured_iso,
        "day": today,
        "venue": 23,
        "no": 2,
        "scheduled_deadline": future_hot.isoformat(timespec="seconds"),
        "page_deadline": None,
        "lead_minutes": 5,
        "win_probs": [0.52, 0.16, 0.12, 0.08, 0.07, 0.05],
        "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.52, "odds": 2.4, "ev": 1.25}],
        "notified": True,
    }
    (preds_dir / f"{today}.jsonl").write_text(json.dumps(pred_hot) + "\n", encoding="utf-8")

    meetings = {
        22: MeetingInfo(venue=22, title="福岡モーニング", day_label="第1日"),
        23: MeetingInfo(venue=23, title="唐津カップ", day_label="第2日"),
    }
    race_details = [
        RaceDetail(day=today, venue=22, no=12, title="福岡最終R", deadline=past_deadline),
        RaceDetail(day=today, venue=23, no=2, title="唐津アツR", deadline=future_hot),
        RaceDetail(day=today, venue=23, no=3, title="唐津通常R", deadline=future_normal),
    ]

    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("ZEEBRA_DISABLE_WEATHER", raising=False)
    monkeypatch.setattr("zeebra.races._extract", lambda _path: "dummy-program")
    monkeypatch.setattr("zeebra.venue_info.parse_meetings", lambda _text, _day: (meetings, race_details))
    monkeypatch.setattr(
        "zeebra.venue_info.fetch_weather",
        lambda venues: (
            {
                22: {
                    "temp_c": 12.0,
                    "weather_code": 0,
                    "icon": "☀️",
                    "label": "快晴",
                    "wind_ms": 2.0,
                    "wind_dir": "北",
                }
            }
            if 22 in venues
            else {}
        ),
    )

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception

    # 全終了の開催場は全体の色が薄いカード表示になり、🔥バッジは出ない
    fukuoka_cards = [m.value for m in at.markdown if "22 福岡（福岡県） / 第1日" in m.value]
    assert len(fukuoka_cards) == 1
    assert "opacity: 0.55" in fukuoka_cards[0]
    assert "（終了）" in fukuoka_cards[0]
    assert "☀️ 快晴  12.0℃  風 北 2.0m/s" in fukuoka_cards[0]
    assert "🔥" not in fukuoka_cards[0]
    assert not at.help
    assert all(
        "DeltaGenerator" not in text
        for text in [m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.text]
    )

    race_el = next(d for d in at.dataframe if "注目EV" in d.value.columns)
    assert list(race_el.proto.selection_mode) == [race_el.proto.SelectionMode.SINGLE_ROW]
    assert race_el.value["レース名"].to_list() == ["唐津アツR", "唐津通常R", "福岡最終R"]
    assert race_el.value["状態"].to_list() == ["記録済", "予定", "終了"]

    # 「アツいレースのみ」チェックでアツいレースだけに絞られる
    hot_cb = next(cb for cb in at.checkbox if cb.label == "アツいレースのみ")
    hot_cb.set_value(True).run(timeout=15)
    assert not at.exception
    race_el = next(d for d in at.dataframe if "注目EV" in d.value.columns)
    assert race_el.value["レース名"].to_list() == ["唐津アツR"]

    # 「アツいレースのみ」を戻し「終了済みを隠す」チェックで予定のみになる
    hot_cb = next(cb for cb in at.checkbox if cb.label == "アツいレースのみ")
    hide_cb = next(cb for cb in at.checkbox if cb.label == "終了済みを隠す")
    hot_cb.set_value(False)
    hide_cb.set_value(True).run(timeout=15)
    assert not at.exception
    race_el = next(d for d in at.dataframe if "注目EV" in d.value.columns)
    assert race_el.value["レース名"].to_list() == ["唐津アツR", "唐津通常R"]


def test_レース詳細パネルは買い方と1着予測確率と未記録メッセージを描画する():
    def _detail_app():
        from zeebra.dashboard import _render_race_detail

        weather = {
            23: {"icon": "☀️", "label": "快晴", "temp_c": 15.0, "wind_ms": 2.5, "wind_dir": "北"},
        }
        _render_race_detail(
            {
                "venue": 23,
                "no": 1,
                "deadline_str": "11:10",
                "meeting_title": "唐津カップ",
                "race_title": "朝1戦",
                "recorded": True,
                "finished": False,
                "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.55, "odds": 2.3, "ev": 1.265}],
                "win_probs": [0.55, 0.15, 0.10, 0.08, 0.07, 0.05],
                "notified": True,
                "status_label": "記録済",
            },
            weather,
        )
        _render_race_detail(
            {
                "venue": 23,
                "no": 2,
                "deadline_str": "11:40",
                "meeting_title": "唐津カップ",
                "race_title": "見送り戦",
                "recorded": True,
                "finished": False,
                "picks": [],
                "win_probs": [0.40, 0.20, 0.15, 0.10, 0.08, 0.07],
                "notified": False,
                "status_label": "記録済",
            },
            weather,
        )
        _render_race_detail(
            {
                "venue": 24,
                "no": 1,
                "deadline_str": "12:10",
                "meeting_title": "大村カップ",
                "race_title": "未記録戦",
                "recorded": False,
                "finished": False,
                "picks": [],
                "win_probs": None,
                "notified": False,
                "status_label": "予定",
            },
            weather,
        )

    at = AppTest.from_function(_detail_app).run(timeout=15)
    assert not at.exception
    markdowns = [m.value for m in at.markdown]
    captions = [c.value for c in at.caption]

    assert any("11:10 23 唐津 1R 朝1戦" in m for m in markdowns)
    assert any("計 100円（1点）" in c for c in captions)
    assert any("見送り推奨" in c for c in captions)
    assert any("オッズ未記録" in c for c in captions)
    assert any("☀️ 快晴  15.0℃  風 北 2.5m/s" in c for c in captions)

    picks_tables = [d.value for d in at.dataframe if "締切前オッズ" in d.value.columns]
    assert picks_tables and picks_tables[0]["金額"].iloc[0] == "100円"
    prob_tables = [d.value for d in at.dataframe if "1着確率" in d.value.columns]
    assert len(prob_tables) == 2
    assert prob_tables[0]["1着確率"].iloc[0] == "55.0%"


def test_開催場カードHTMLは太字省略タイトルとエスケープと通常フォント場名行と同一サイズ薄色の時間天気行を組み立てる():
    from zeebra.dashboard import _venue_card_html

    raw_title = '<script>alert("xss")</script> 第5回 & "多摩川" 特別杯'
    escaped_title = "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt; 第5回 &amp; &quot;多摩川&quot; 特別杯"

    active_html = _venue_card_html(
        title=raw_title,
        venue_header="05 多摩川（東京都） / 第5日",
        progress_text="0/12 R",
        time_range="08:35〜14:08",
        weather_text="☀️ 快晴  1.1℃  風 西 1.3m/s",
        all_finished=False,
        has_upcoming_ev=True,
    )

    # 1行目: 太字・1行省略・エスケープ済みタイトル＆title属性・EVバッジ
    assert "<script>" not in active_html
    assert f'title="{escaped_title}"' in active_html
    assert f">{escaped_title}</div>" in active_html
    assert "font-weight: 700;" in active_html
    assert "white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" in active_html
    assert "🔥" in active_html

    # 2行目: 通常フォントの場名/開催日行と同じ行の進捗
    assert "font-weight: 400;" in active_html
    assert "05 多摩川（東京都） / 第5日" in active_html
    assert "0/12 R" in active_html

    # 3行目: 時間と天気が同じ薄色・同一文字サイズのコンテナに入る
    line3_marker = (
        'font-weight: 400; font-size: 0.8rem; color: rgba(128, 128, 128, 0.9); margin-bottom: 8px;">'
        "<span>08:35〜14:08</span><span>☀️ 快晴  1.1℃  風 西 1.3m/s</span></div>"
    )
    assert line3_marker in active_html
    assert "opacity: 0.55;" not in active_html

    # 終了済みカードは全体の色を薄くし、EVバッジを出さない
    finished_html = _venue_card_html(
        title="終了タイトル",
        venue_header="05 多摩川（東京都） / 第5日",
        progress_text="12/12 R",
        time_range="08:35〜14:08",
        weather_text=None,
        all_finished=True,
        has_upcoming_ev=True,
    )
    assert "opacity: 0.55;" in finished_html
    assert "12/12 R（終了）" in finished_html
    assert "天候: 取得不可" in finished_html
    assert "🔥" not in finished_html


def test_開催場カードのボタン押下でモーダルにどこに何枚を表示し下の全場タイムラインは維持する(tmp_path, monkeypatch):
    now = datetime.now(JST)
    today = now.strftime("%Y%m%d")
    d_past = now - timedelta(minutes=30)
    d1 = now + timedelta(minutes=20)
    d2 = now + timedelta(minutes=40)
    d3 = now + timedelta(minutes=60)
    d4 = now + timedelta(minutes=80)

    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"placeholder")
    preds_dir = tmp_path / "predictions"
    preds_dir.mkdir(parents=True)
    captured_iso = (now - timedelta(minutes=1)).isoformat(timespec="seconds")

    # 23 唐津: 1R は終了済、2R は未終了・買い目2点（EV順確認・2枚含む）、3R は未記録
    # 24 大村: 1R は記録済・候補なし（見送り）
    # 22 福岡: 1R は未記録のみ（タイトルなし・天候なし）
    preds = [
        {
            "captured_at": (d_past - timedelta(minutes=5)).isoformat(timespec="seconds"),
            "day": today,
            "venue": 23,
            "no": 1,
            "scheduled_deadline": d_past.isoformat(timespec="seconds"),
            "page_deadline": None,
            "lead_minutes": 5,
            "win_probs": [0.50, 0.20, 0.10, 0.08, 0.07, 0.05],
            "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.50, "odds": 2.4, "ev": 1.20}],
            "notified": True,
        },
        {
            "captured_at": captured_iso,
            "day": today,
            "venue": 23,
            "no": 2,
            "scheduled_deadline": d1.isoformat(timespec="seconds"),
            "page_deadline": None,
            "lead_minutes": 5,
            "win_probs": [0.58, 0.14, 0.10, 0.08, 0.06, 0.04],
            "picks": [
                {"kind": "2連単", "ticket": "1-2", "yen": 200, "prob": 0.22, "odds": 5.2, "ev": 1.14},
                {"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.58, "odds": 2.1, "ev": 1.22},
            ],
            "notified": True,
        },
        {
            "captured_at": captured_iso,
            "day": today,
            "venue": 24,
            "no": 1,
            "scheduled_deadline": d3.isoformat(timespec="seconds"),
            "page_deadline": None,
            "lead_minutes": 5,
            "win_probs": [0.45, 0.20, 0.15, 0.10, 0.06, 0.04],
            "picks": [],
            "notified": False,
        },
    ]
    (preds_dir / f"{today}.jsonl").write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")

    meetings = {
        23: MeetingInfo(venue=23, title="第67回佐賀県選手権 唐津ぴ~ぷる杯", day_label="第2日"),
        24: MeetingInfo(venue=24, title="大村ナイター", day_label="第6日"),
        22: MeetingInfo(venue=22, title="", day_label="初日"),
    }
    race_details = [
        RaceDetail(day=today, venue=23, no=1, title="唐津終了戦", deadline=d_past),
        RaceDetail(day=today, venue=23, no=2, title="唐津2R特賞", deadline=d1),
        RaceDetail(day=today, venue=23, no=3, title="唐津3R一般", deadline=d2),
        RaceDetail(day=today, venue=24, no=1, title="大村見送り戦", deadline=d3),
        RaceDetail(day=today, venue=22, no=1, title="福岡未記録戦", deadline=d4),
    ]

    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("ZEEBRA_DISABLE_WEATHER", raising=False)
    monkeypatch.setattr("zeebra.races._extract", lambda _path: "dummy-program")
    monkeypatch.setattr("zeebra.venue_info.parse_meetings", lambda _text, _day: (meetings, race_details))
    monkeypatch.setattr(
        "zeebra.venue_info.fetch_weather",
        lambda venues: (
            {
                23: {
                    "temp_c": 14.5,
                    "weather_code": 0,
                    "icon": "☀️",
                    "label": "快晴",
                    "wind_ms": 3.2,
                    "wind_dir": "北西",
                }
            }
            if 23 in venues
            else {}
        ),
    )

    def _assert_no_magic_dump(app):
        assert not app.exception
        assert not app.help
        texts = [m.value for m in app.markdown] + [c.value for c in app.caption] + [t.value for t in app.text]
        assert all("DeltaGenerator" not in text for text in texts)

    def _get_open_dialog(app):
        event_block = app._tree[2]
        dialogs = [child for child in event_block.children.values() if getattr(child, "type", None) == "dialog"]
        return dialogs[0] if dialogs else None

    # 初期状態: ダイアログなし、ボタンは「🔥 かけ方を見る (N点)」/「かけ方を見る」、全場タイムライン表示
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    _assert_no_magic_dump(at)
    assert _get_open_dialog(at) is None
    assert at.button(key="venue_card_23").label == "🔥 かけ方を見る (2点)"
    assert at.button(key="venue_card_24").label == "かけ方を見る"
    assert at.button(key="venue_card_22").label == "かけ方を見る"
    assert "selected_venue" not in at.session_state
    assert any(
        "全3場。これからのアツいレースを先頭に、ほかは締切時刻順（行クリックで1レース詳細）" in c.value
        for c in at.caption
    )
    timeline_el = next(d for d in at.dataframe if "注目EV" in d.value.columns)
    assert timeline_el.value["レース名"].to_list() == [
        "唐津2R特賞",
        "唐津3R一般",
        "大村見送り戦",
        "福岡未記録戦",
        "唐津終了戦",
    ]

    # パターン1: 買い目あり（23 唐津）モーダルを開く
    at.button(key="venue_card_23").click().run(timeout=15)
    _assert_no_magic_dump(at)
    assert "selected_venue" not in at.session_state
    assert not any(b.label == "全場表示に戻す" for b in at.button)

    # 下の全場タイムラインは全場のまま維持される
    timeline_el = next(d for d in at.dataframe if "注目EV" in d.value.columns)
    assert len(timeline_el.value) == 5
    assert set(timeline_el.value["場"].to_list()) == {"23 唐津", "24 大村", "22 福岡"}

    dlg = _get_open_dialog(at)
    assert dlg is not None
    assert dlg.proto.dialog.title == "23 唐津 — 第67回佐賀県選手権 唐津ぴ~ぷる杯"
    assert dlg.proto.dialog.width == dlg.proto.dialog.LARGE

    dlg_captions = [c.value for c in dlg.caption]
    assert any("佐賀県" in c and "第2日" in c and "進捗 2/3 R" in c and "☀️ 快晴" in c for c in dlg_captions)
    assert any("どこに何枚（現在の買い目）" in m.value for m in dlg.markdown)
    assert any("全レースと買い方" in m.value for m in dlg.markdown)

    dlg_metrics = {m.label: m for m in dlg.metric}
    gray = dlg_metrics["買い目点数"].proto.MetricColor.GRAY
    assert dlg_metrics["買い目点数"].value == "2点"
    assert dlg_metrics["合計枚数"].value == "3枚"
    assert dlg_metrics["合計金額"].value == "300円"
    assert dlg_metrics["買い目点数"].color == gray
    assert dlg_metrics["合計枚数"].color == gray
    assert dlg_metrics["合計金額"].color == gray

    # 買い目表: 未終了分のみ、(deadline, -ev) 順で単勝1(1枚/100円) -> 2連単1-2(2枚/200円)
    picks_el = next(d for d in dlg.dataframe if "枚数" in d.value.columns)
    picks_df = picks_el.value
    assert list(picks_df.columns) == [
        "R",
        "締切",
        "レース名",
        "券種",
        "組",
        "枚数",
        "金額",
        "的中確率",
        "オッズ",
        "EV",
        "通知",
    ]
    picks_cols = json.loads(picks_el.proto.columns)
    assert picks_cols["R"]["width"] == 44
    assert picks_cols["締切"]["width"] == 62
    assert picks_cols["レース名"]["width"] == "medium"
    assert picks_cols["枚数"]["width"] == 56
    assert picks_cols["通知"]["width"] == 48
    assert len(picks_df) == 2
    assert picks_df["券種"].to_list() == ["単勝", "2連単"]
    assert picks_df["組"].to_list() == ["1", "1-2"]
    assert picks_df["枚数"].to_list() == ["1枚", "2枚"]
    assert picks_df["金額"].to_list() == ["100円", "200円"]
    assert picks_df["通知"].to_list() == ["済", "済"]

    # 全レースと買い方: 未終了昇順 -> 終了済昇順、人間向けかけ方表記
    all_races_el = next(d for d in dlg.dataframe if "かけ方" in d.value.columns)
    all_races_df = all_races_el.value
    assert list(all_races_df.columns) == ["R", "締切", "状態", "レース名", "かけ方"]
    all_races_cols = json.loads(all_races_el.proto.columns)
    assert all_races_cols["R"]["width"] == 44
    assert all_races_cols["締切"]["width"] == 62
    assert all_races_cols["状態"]["width"] == 56
    assert all_races_cols["レース名"]["width"] == "medium"
    assert all_races_cols["かけ方"]["width"] == "large"
    assert all_races_df["レース名"].to_list() == ["唐津2R特賞", "唐津3R一般", "唐津終了戦"]
    assert all_races_df["かけ方"].to_list() == [
        "単勝 1 を1枚 (100円) / 2連単 1-2 を2枚 (200円)",
        "未記録（締切5分前に計算）",
        "単勝 1 を1枚 (100円)",
    ]

    # 1着予測確率 expander（既定閉じ）
    prob_expanders = [e for e in dlg.expander if e.label == "1着予測確率（記録済レース）"]
    assert len(prob_expanders) == 1
    assert not prob_expanders[0].proto.expanded
    prob_df = prob_expanders[0].dataframe[0].value
    assert list(prob_df.columns) == ["締切", "R", "レース名", "1号艇", "2号艇", "3号艇", "4号艇", "5号艇", "6号艇"]
    assert prob_df["1号艇"].to_list() == ["58.0%", "50.0%"]

    # パターン2: 記録済みだが候補なし（24 大村）
    at.button(key="venue_card_24").click().run(timeout=15)
    _assert_no_magic_dump(at)
    dlg = _get_open_dialog(at)
    assert dlg is not None
    assert dlg.proto.dialog.title == "24 大村 — 大村ナイター"
    assert any("天候: 取得不可" in c.value for c in dlg.caption)
    assert any(
        "現在の記録済みレースでは、通知ルール（2連単・2連複、確率30%以上・EV>1.5）を満たす買い目はありません（見送り推奨）。"
        in i.value
        for i in dlg.info
    )
    assert not dlg.metric
    all_races_df = next(d.value for d in dlg.dataframe if "かけ方" in d.value.columns)
    assert all_races_df["かけ方"].to_list() == ["見送り"]
    assert len([e for e in dlg.expander if e.label == "1着予測確率（記録済レース）"]) == 1

    # パターン3: 未記録のみ・タイトルなし（22 福岡）
    at.button(key="venue_card_22").click().run(timeout=15)
    _assert_no_magic_dump(at)
    dlg = _get_open_dialog(at)
    assert dlg is not None
    assert dlg.proto.dialog.title == "22 福岡"
    assert any("天候: 取得不可" in c.value for c in dlg.caption)
    assert any(
        "まだオッズ未記録のため買い目は未確定です（各レース締切5分前に自動取得・計算します）。" in i.value
        for i in dlg.info
    )
    assert not dlg.metric
    all_races_df = next(d.value for d in dlg.dataframe if "かけ方" in d.value.columns)
    assert all_races_df["かけ方"].to_list() == ["未記録（締切5分前に計算）"]
    assert not dlg.expander

    # 下の全場タイムラインは依然として全場表示のまま
    timeline_el = next(d for d in at.dataframe if "注目EV" in d.value.columns)
    assert len(timeline_el.value) == 5


def test_モーダル関数は未終了複数レースの買い目を締切とEV順で集計する():
    def _modal_app():
        from datetime import datetime

        from zeebra.dashboard import _show_venue_modal
        from zeebra.schedule import JST
        from zeebra.venue_info import MeetingInfo

        venue_races = [
            {
                "venue": 23,
                "no": 2,
                "deadline": datetime(2026, 12, 30, 12, 0, tzinfo=JST),
                "deadline_str": "12:00",
                "meeting_title": "唐津カップ",
                "race_title": "後半戦",
                "recorded": True,
                "finished": False,
                "picks": [{"kind": "単勝", "ticket": "2", "yen": 300, "prob": 0.30, "odds": 4.5, "ev": 1.35}],
                "max_ev": 1.35,
                "hot_level": "super",
                "win_probs": [0.25, 0.30, 0.15, 0.12, 0.10, 0.08],
                "notified": False,
                "status_label": "記録済",
                "ev_label": "🔥🔥 1.35 (1点)",
            },
            {
                "venue": 23,
                "no": 1,
                "deadline": datetime(2026, 12, 30, 11, 30, tzinfo=JST),
                "deadline_str": "11:30",
                "meeting_title": "唐津カップ",
                "race_title": "前半戦",
                "recorded": True,
                "finished": False,
                "picks": [
                    {"kind": "2連単", "ticket": "1-3", "yen": 100, "prob": 0.15, "odds": 7.5, "ev": 1.125},
                    {"kind": "単勝", "ticket": "1", "yen": 200, "prob": 0.55, "odds": 2.3, "ev": 1.265},
                ],
                "max_ev": 1.265,
                "hot_level": "super",
                "win_probs": [0.55, 0.15, 0.10, 0.08, 0.07, 0.05],
                "notified": True,
                "status_label": "記録済",
                "ev_label": "🔥🔥 1.26 (2点)",
            },
        ]
        _show_venue_modal(
            23,
            MeetingInfo(venue=23, title="唐津カップ", day_label="第3日"),
            venue_races,
            {"icon": "🌤️", "label": "晴れ", "temp_c": 16.0, "wind_ms": 2.0, "wind_dir": "南"},
        )

    at = AppTest.from_function(_modal_app).run(timeout=15)
    assert not at.exception
    assert not at.help
    texts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.text]
    assert all("DeltaGenerator" not in text for text in texts)

    dlg = next(child for child in at._tree[2].children.values() if getattr(child, "type", None) == "dialog")
    assert dlg.proto.dialog.title == "23 唐津 — 唐津カップ"
    metrics = {m.label: m.value for m in dlg.metric}
    assert metrics == {"買い目点数": "3点", "合計枚数": "6枚", "合計金額": "600円"}

    picks_df = next(d.value for d in dlg.dataframe if "枚数" in d.value.columns)
    assert picks_df["R"].to_list() == [1, 1, 2]
    assert picks_df["組"].to_list() == ["1", "1-3", "2"]
    assert picks_df["枚数"].to_list() == ["2枚", "1枚", "3枚"]
    assert picks_df["金額"].to_list() == ["200円", "100円", "300円"]


def test_ML精度推移タブに読み方講座expanderが描画されmagicダンプが出ない(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    _write_jsonl(metrics_dir / "daily.jsonl", [_sample_daily_row(full=_sample_full_metrics())])
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert not at.help
    all_texts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.text]
    assert all("DeltaGenerator" not in text for text in all_texts)

    acc_tab = next(t for t in at.tabs if t.label == "ML精度推移")
    guides = [e for e in acc_tab.expander if e.label == "サルでもわかる読み方講座（専門用語なし）"]
    assert len(guides) == 1
    guide = guides[0]
    assert not guide.proto.expanded

    body = "\n".join(m.value for m in guide.markdown)
    for keyword in (
        "vs 艇番平均",
        "1着 log-loss",
        "1着的中率",
        "Brier score",
        "3連単 log-loss",
        "キャリブレーション",
        "blind",
        "full",
        "よくある勘違い",
    ):
        assert keyword in body

    # 他のタブには描画されていないこと
    for tab in at.tabs:
        if tab.label != "ML精度推移":
            assert not any(e.label == "サルでもわかる読み方講座（専門用語なし）" for e in tab.expander)


def _touch_lzh(directory, prefix, day, content=b"lzh"):
    (directory / f"{prefix}{day:%y%m%d}.lzh").write_bytes(content)


def test_アーカイブ集計は連続データで期間と月数を返し欠損ゼロと判定する(tmp_path):
    from zeebra.dashboard import _summarize_archive

    start = date(2026, 11, 1)
    for offset in range(30):
        day = start + timedelta(days=offset)
        _touch_lzh(tmp_path, "k", day)
        _touch_lzh(tmp_path, "b", day)

    summary = _summarize_archive(tmp_path, today=date(2026, 12, 1))
    assert len(summary["k_days"]) == 30
    assert len(summary["b_days"]) == 30
    assert summary["k_days"][0] == date(2026, 11, 1)
    assert summary["k_days"][-1] == date(2026, 11, 30)
    assert summary["span_days"] == 30
    assert summary["months"] == pytest.approx(30 / 30.4375)
    assert summary["start_day"] == "2026-11-01"
    assert summary["end_day"] == "2026-11-30"
    assert summary["missing_k_in_span"] == 0
    assert summary["unpaired_k"] == 0
    assert summary["unpaired_b_past"] == 0
    assert summary["has_today_program"] is False


def test_アーカイブ集計は当日番組表だけbが1件多くても欠損扱いしない(tmp_path):
    from zeebra.dashboard import _summarize_archive

    today = date(2026, 12, 30)
    for offset in (3, 2, 1):
        day = today - timedelta(days=offset)
        _touch_lzh(tmp_path, "k", day)
        _touch_lzh(tmp_path, "b", day)
    _touch_lzh(tmp_path, "b", today)

    summary = _summarize_archive(tmp_path, today=today)
    assert summary["span_days"] == 3
    assert len(summary["b_days"]) == 4
    assert summary["missing_k_in_span"] == 0
    assert summary["unpaired_k"] == 0
    assert summary["unpaired_b_past"] == 0
    assert summary["has_today_program"] is True


def test_アーカイブ集計は期間内欠損と片方のみと空ファイルと不正ファイル名を正しく扱う(tmp_path):
    from zeebra.dashboard import _summarize_archive

    today = date(2026, 12, 10)
    # 12/01: k/b 揃い
    _touch_lzh(tmp_path, "k", date(2026, 12, 1))
    _touch_lzh(tmp_path, "b", date(2026, 12, 1))
    # 12/02: k 欠損（0バイトの k は無効扱い）・b はある -> missing_k_in_span + unpaired_b_past
    _touch_lzh(tmp_path, "k", date(2026, 12, 2), content=b"")
    _touch_lzh(tmp_path, "b", date(2026, 12, 2))
    # 12/03: k/b 両方欠損 -> missing_k_in_span
    # 12/04: k のみ（b は 0 バイト） -> unpaired_k
    _touch_lzh(tmp_path, "k", date(2026, 12, 4))
    _touch_lzh(tmp_path, "b", date(2026, 12, 4), content=b"")
    # 12/05: k/b 揃い
    _touch_lzh(tmp_path, "k", date(2026, 12, 5))
    _touch_lzh(tmp_path, "b", date(2026, 12, 5))
    # 12/09 (過去日): b のみ -> unpaired_b_past
    _touch_lzh(tmp_path, "b", date(2026, 12, 9))
    # 不正ファイル名は無視
    (tmp_path / "k_backup.lzh").write_bytes(b"lzh")
    (tmp_path / "b260230.lzh").write_bytes(b"lzh")

    summary = _summarize_archive(tmp_path, today=today)
    assert summary["k_days"] == [date(2026, 12, 1), date(2026, 12, 4), date(2026, 12, 5)]
    assert summary["b_days"] == [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 5), date(2026, 12, 9)]
    assert summary["span_days"] == 3
    assert summary["start_day"] == "2026-12-01"
    assert summary["end_day"] == "2026-12-05"
    assert summary["missing_k_in_span"] == 2
    assert summary["unpaired_k"] == 1
    assert summary["unpaired_b_past"] == 2
    assert summary["has_today_program"] is False


def test_アーカイブ集計は空ディレクトリでもエラーなくゼロを返す(tmp_path):
    from zeebra.dashboard import _summarize_archive

    summary = _summarize_archive(tmp_path, today=date(2026, 12, 30))
    assert summary == {
        "k_days": [],
        "b_days": [],
        "span_days": 0,
        "months": 0.0,
        "start_day": None,
        "end_day": None,
        "missing_k_in_span": 0,
        "unpaired_k": 0,
        "unpaired_b_past": 0,
        "has_today_program": False,
    }


def test_運用ログタブは判断に使える4KPIとファイル数キャプションを描画しmagicダンプを出さない(tmp_path, monkeypatch):
    today = datetime.now(JST).date()
    start = today - timedelta(days=30)
    for offset in range(30):
        day = start + timedelta(days=offset)
        _touch_lzh(tmp_path, "k", day)
        _touch_lzh(tmp_path, "b", day)
    _touch_lzh(tmp_path, "b", today)

    metrics_dir = tmp_path / "metrics"
    _write_jsonl(metrics_dir / "daily.jsonl", [_sample_daily_row(day=(today - timedelta(days=1)).strftime("%y%m%d"))])
    _write_jsonl(metrics_dir / "picks.jsonl", _sample_picks("live") + _sample_picks("ev"))
    (metrics_dir / "status.json").write_text(
        json.dumps(
            {
                "last_sync_at": f"{today.isoformat()}T07:30:00+09:00",
                "total_result_days": 30,
                "latest_result_day": (today - timedelta(days=1)).strftime("%y%m%d"),
                "evaluated_days": 1,
                # 朝の集計時点の値。指標は記録ファイルから数えるので使われない
                "odds_races": 0,
                "prediction_races": 0,
            }
        ),
        encoding="utf-8",
    )

    day = today.strftime("%Y%m%d")
    row = {
        "captured_at": f"{today.isoformat()}T10:25:00+09:00",
        "day": day,
        "venue": 24,
        "odds": {"単勝": {"1": 2.2}},
        "scheduled_deadline": f"{today.isoformat()}T10:30:00+09:00",
    }
    # 1R の行は2つあるが1件と数える
    _write_jsonl(tmp_path / "odds" / f"{day}.jsonl", [row | {"no": no} for no in (1, 1, 2, 3)])
    _write_jsonl(tmp_path / "predictions" / f"{day}.jsonl", [row | {"no": no} for no in (1, 1, 2)])

    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("zeebra.races._extract", lambda _path: "")
    monkeypatch.setattr("zeebra.venue_info.parse_meetings", lambda _text, _day: ({}, []))

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert not at.help
    all_texts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.text]
    assert all("DeltaGenerator" not in text for text in all_texts)

    ops_tab = next(t for t in at.tabs if t.label == "運用・ログ")
    ops_metrics = {m.label: m for m in ops_tab.metric}
    gray = ops_metrics["学習データ期間"].proto.MetricColor.GRAY

    assert ops_metrics["学習データ期間"].value == f"約{30 / 30.4375:.1f}ヶ月分"
    assert (
        ops_metrics["学習データ期間"].delta == f"{start.isoformat()}〜{(today - timedelta(days=1)).isoformat()}（30日）"
    )
    assert ops_metrics["学習データ期間"].color == gray

    assert ops_metrics["成績 / 番組表の欠損"].value == "0 日"
    assert ops_metrics["成績 / 番組表の欠損"].delta == "欠損なし / 本日番組表あり"
    assert ops_metrics["成績 / 番組表の欠損"].color == gray
    assert not ops_tab.warning

    assert ops_metrics["オッズ記録済R"].value == "3 R"
    assert ops_metrics["オッズ記録済R"].delta == "EV検証目安 1,500R の 0.2%"
    assert ops_metrics["オッズ記録済R"].color == gray

    assert ops_metrics["ライブ予測記録済R"].value == "2 R"
    assert ops_metrics["ライブ予測記録済R"].delta == "結果突合済 10 R"
    assert ops_metrics["ライブ予測記録済R"].color == gray

    assert any("ファイル数: 成績 k 30件 / 番組表 b 31件（当日分含む）" in c.value for c in ops_tab.caption)


def test_運用ログタブは欠損があるとき警告と内訳を出し空データのときはなしを表示する(tmp_path, monkeypatch):
    today = datetime.now(JST).date()
    # 欠損ありケース: 3日前 k/b あり、2日前 b のみ（k 欠損）、1日前 k のみ（b 欠損）
    _touch_lzh(tmp_path, "k", today - timedelta(days=3))
    _touch_lzh(tmp_path, "b", today - timedelta(days=3))
    _touch_lzh(tmp_path, "b", today - timedelta(days=2))
    _touch_lzh(tmp_path, "k", today - timedelta(days=1))

    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert not at.help

    ops_tab = next(t for t in at.tabs if t.label == "運用・ログ")
    ops_metrics = {m.label: m for m in ops_tab.metric}
    red = ops_metrics["成績 / 番組表の欠損"].proto.MetricColor.RED

    # 問題日は 2日前 と 1日前 の計 2 日（重複カウントしない）
    assert ops_metrics["成績 / 番組表の欠損"].value == "2 日"
    assert ops_metrics["成績 / 番組表の欠損"].color == red
    assert "本日番組表なし" in ops_metrics["成績 / 番組表の欠損"].delta
    assert len(ops_tab.warning) == 1
    warn_text = ops_tab.warning[0].value
    assert "期間内欠損 k 1日" in warn_text
    assert "片方のみ 2日" in warn_text
    assert "本日番組表なし" in warn_text
    assert any(
        "ファイル数: 成績 k 2件 / 番組表 b 2件" in c.value and "当日分含む" not in c.value for c in ops_tab.caption
    )

    # 空データケース
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(empty_dir))
    at_empty = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at_empty.exception
    assert not at_empty.help
    empty_ops = next(t for t in at_empty.tabs if t.label == "運用・ログ")
    empty_metrics = {m.label: m for m in empty_ops.metric}
    assert empty_metrics["学習データ期間"].value == "なし"
    assert empty_metrics["学習データ期間"].delta == "0日"
    assert empty_metrics["成績 / 番組表の欠損"].value == "0 日"
    assert not empty_ops.warning


def test_タイムラインバー計算は通常時間帯と軸外クランプと最小幅と現在時刻ラインを返す():
    from zeebra.dashboard import _timeline_bar_metrics

    # 通常時間帯: 08:00〜22:00 (14時間 = 840分) の中で 08:42〜15:42 (7時間 = 50%)、現在 15:00 (50%)
    normal = _timeline_bar_metrics(
        datetime(2026, 12, 30, 8, 42, tzinfo=JST),
        datetime(2026, 12, 30, 15, 42, tzinfo=JST),
        datetime(2026, 12, 30, 15, 0, tzinfo=JST),
    )
    assert normal["left_pct"] == pytest.approx(5.0)
    assert normal["width_pct"] == pytest.approx(50.0)
    assert normal["now_pct"] == pytest.approx(50.0)

    # 軸外クランプ（両端はみ出し）+ 現在時刻が軸より前 (07:59 -> None)
    clamped_wide = _timeline_bar_metrics(
        datetime(2026, 12, 30, 7, 0, tzinfo=JST),
        datetime(2026, 12, 30, 23, 0, tzinfo=JST),
        datetime(2026, 12, 30, 7, 59, tzinfo=JST),
    )
    assert clamped_wide["left_pct"] == pytest.approx(0.0)
    assert clamped_wide["width_pct"] == pytest.approx(100.0)
    assert clamped_wide["now_pct"] is None

    # 軸より前に完全収束 (06:00〜07:30) -> 左端 0% で最小幅 1.0%、現在時刻 08:00 は境界内 0.0%
    before_axis = _timeline_bar_metrics(
        datetime(2026, 12, 30, 6, 0, tzinfo=JST),
        datetime(2026, 12, 30, 7, 30, tzinfo=JST),
        datetime(2026, 12, 30, 8, 0, tzinfo=JST),
    )
    assert before_axis["left_pct"] == pytest.approx(0.0)
    assert before_axis["width_pct"] == pytest.approx(1.0)
    assert before_axis["now_pct"] == pytest.approx(0.0)

    # 軸より後に完全収束 (22:15〜23:00) -> 最小幅 1.0% がはみ出さないよう left=99.0%、現在時刻 22:01 -> None
    after_axis = _timeline_bar_metrics(
        datetime(2026, 12, 30, 22, 15, tzinfo=JST),
        datetime(2026, 12, 30, 23, 0, tzinfo=JST),
        datetime(2026, 12, 30, 22, 1, tzinfo=JST),
    )
    assert after_axis["left_pct"] == pytest.approx(99.0)
    assert after_axis["width_pct"] == pytest.approx(1.0)
    assert after_axis["now_pct"] is None

    # 1レースのみの同刻開催 (15:00〜15:00) -> 最小幅 1.0%、現在時刻 22:00 は境界内 100.0%
    single_race = _timeline_bar_metrics(
        datetime(2026, 12, 30, 15, 0, tzinfo=JST),
        datetime(2026, 12, 30, 15, 0, tzinfo=JST),
        datetime(2026, 12, 30, 22, 0, tzinfo=JST),
    )
    assert single_race["left_pct"] == pytest.approx(50.0)
    assert single_race["width_pct"] == pytest.approx(1.0)
    assert single_race["now_pct"] == pytest.approx(100.0)

    # 時刻未定 (None) でもエラーなく now_pct のみ返す
    missing = _timeline_bar_metrics(None, None, datetime(2026, 12, 30, 15, 0, tzinfo=JST))
    assert missing == {"left_pct": None, "width_pct": None, "now_pct": pytest.approx(50.0)}


def test_開催場タイムラインHTMLはバー色分けと現在時刻赤ラインとエスケープとスケールヘッダを描画する():
    from zeebra.dashboard import (
        _BAR_COLOR_ACTIVE,
        _BAR_COLOR_EV,
        _BAR_COLOR_FINISHED,
        _BAR_NOW_COLOR,
        _timeline_scale_header_html,
        _venue_card_html,
    )

    scale_html = _timeline_scale_header_html()
    for tick in ("08:00", "11:00", "14:00", "17:00", "20:00", "22:00"):
        assert tick in scale_html

    ev_html = _venue_card_html(
        title="<b>EV場</b>",
        venue_header="05 多摩川（東京都） / 第5日",
        progress_text="3/12 R",
        time_range="08:35〜14:08",
        weather_text="☀️ 快晴",
        all_finished=False,
        has_upcoming_ev=True,
        bar_metrics={"left_pct": 4.17, "width_pct": 39.64, "now_pct": 25.0},
    )
    assert "<b>" not in ev_html
    assert "&lt;b&gt;EV場&lt;/b&gt;" in ev_html
    assert 'data-role="timeline-track"' in ev_html
    assert 'data-role="timeline-bar"' in ev_html
    assert "left: 4.17%; width: 39.64%;" in ev_html
    assert f"background: {_BAR_COLOR_EV};" in ev_html
    assert 'data-role="timeline-now"' in ev_html
    assert f"left: 25.00%; width: 2px; background: {_BAR_NOW_COLOR};" in ev_html

    normal_html = _venue_card_html(
        title="通常開催",
        venue_header="06 浜名湖（静岡県） / 第1日",
        progress_text="0/12 R",
        time_range="10:30〜16:30",
        weather_text=None,
        all_finished=False,
        has_upcoming_ev=False,
        bar_metrics={"left_pct": 17.86, "width_pct": 42.86, "now_pct": None},
    )
    assert f"background: {_BAR_COLOR_ACTIVE};" in normal_html
    assert 'data-role="timeline-now"' not in normal_html

    finished_html = _venue_card_html(
        title="終了開催",
        venue_header="23 唐津（佐賀県） / 最終日",
        progress_text="12/12 R",
        time_range="08:30〜14:00",
        weather_text=None,
        all_finished=True,
        has_upcoming_ev=True,
        bar_metrics={"left_pct": 3.57, "width_pct": 39.29, "now_pct": 60.0},
    )
    assert "opacity: 0.55;" in finished_html
    assert f"background: {_BAR_COLOR_FINISHED};" in finished_html
    assert "🔥" not in finished_html
    assert 'data-role="timeline-now"' in finished_html


def test_本日の開催場はアツい場を先頭にほかは開始時刻順の縦積みタイムラインと現在時刻赤ラインとモーダル起動を描画する(
    tmp_path, monkeypatch
):
    now = datetime(2026, 12, 30, 14, 30, tzinfo=JST)
    today = "20261230"

    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"placeholder")
    preds_dir = tmp_path / "predictions"
    preds_dir.mkdir(parents=True)
    # 06 浜名湖 (デイ・同率 10:30 開始、場コード昇順で 12 住之江より上) に未終了 EV 候補を1点付与
    pred = {
        "captured_at": "2026-12-30T14:35:00+09:00",
        "day": today,
        "venue": 6,
        "no": 9,
        "scheduled_deadline": "2026-12-30T14:40:00+09:00",
        "page_deadline": "14:40",
        "lead_minutes": 5,
        "win_probs": [0.55, 0.15, 0.10, 0.08, 0.07, 0.05],
        "picks": [{"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.55, "odds": 2.2, "ev": 1.21}],
        "notified": True,
    }
    (preds_dir / f"{today}.jsonl").write_text(json.dumps(pred) + "\n", encoding="utf-8")

    # 並び順の検証ポイント:
    # - 23 唐津: モーニング 08:30〜14:00 (14:30 時点で全終了 -> 一番下、opacity: 0.55)
    # - 06 浜名湖: デイ 10:30〜16:30 (これからのアツいレースがあるので 1番目)
    # - 18 徳山: モーニング 08:45〜14:50 (開始が早いので、アツくない場の中では先頭の 2番目)
    # - 12 住之江: デイ 10:30〜16:20 (3番目、XSS文字入りタイトル)
    # - 24 大村: ナイター 15:15〜20:40 (4番目)
    meetings = {
        24: MeetingInfo(venue=24, title="大村ナイター杯", day_label="第3日"),
        12: MeetingInfo(venue=12, title="<img src=x onerror=alert(1)> 住之江デイレース", day_label="第2日"),
        6: MeetingInfo(venue=6, title="浜名湖デイカップ", day_label="第4日"),
        18: MeetingInfo(venue=18, title="徳山モーニング杯", day_label="第1日"),
        23: MeetingInfo(venue=23, title="唐津早朝カップ", day_label="最終日"),
    }
    race_details = [
        RaceDetail(day=today, venue=23, no=1, title="唐津1R", deadline=datetime(2026, 12, 30, 8, 30, tzinfo=JST)),
        RaceDetail(day=today, venue=23, no=12, title="唐津12R", deadline=datetime(2026, 12, 30, 14, 0, tzinfo=JST)),
        RaceDetail(day=today, venue=18, no=1, title="徳山1R", deadline=datetime(2026, 12, 30, 8, 45, tzinfo=JST)),
        RaceDetail(day=today, venue=18, no=12, title="徳山12R", deadline=datetime(2026, 12, 30, 14, 50, tzinfo=JST)),
        RaceDetail(day=today, venue=6, no=1, title="浜名湖1R", deadline=datetime(2026, 12, 30, 10, 30, tzinfo=JST)),
        RaceDetail(day=today, venue=6, no=9, title="浜名湖9R", deadline=datetime(2026, 12, 30, 14, 40, tzinfo=JST)),
        RaceDetail(day=today, venue=6, no=12, title="浜名湖12R", deadline=datetime(2026, 12, 30, 16, 30, tzinfo=JST)),
        RaceDetail(day=today, venue=12, no=1, title="住之江1R", deadline=datetime(2026, 12, 30, 10, 30, tzinfo=JST)),
        RaceDetail(day=today, venue=12, no=12, title="住之江12R", deadline=datetime(2026, 12, 30, 16, 20, tzinfo=JST)),
        RaceDetail(day=today, venue=24, no=1, title="大村1R", deadline=datetime(2026, 12, 30, 15, 15, tzinfo=JST)),
        RaceDetail(day=today, venue=24, no=12, title="大村12R", deadline=datetime(2026, 12, 30, 20, 40, tzinfo=JST)),
    ]

    monkeypatch.setattr("zeebra.dashboard._extract", lambda _path: "dummy-program")
    monkeypatch.setattr("zeebra.dashboard.parse_meetings", lambda _text, _day: (meetings, race_details))

    def _today_app(data_dir_str, now_iso):
        from datetime import datetime
        from pathlib import Path

        from zeebra.dashboard import _render_today

        _render_today(Path(data_dir_str), {}, now=datetime.fromisoformat(now_iso))

    at = AppTest.from_function(_today_app, args=(str(tmp_path), now.isoformat())).run(timeout=15)
    assert not at.exception
    assert not at.warning
    assert not at.help
    all_texts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.text]
    assert all("DeltaGenerator" not in text for text in all_texts)

    # 薄い1行スケールヘッダが出ている
    scale_blocks = [m.value for m in at.markdown if 'data-role="timeline-scale"' in m.value]
    assert len(scale_blocks) == 1
    for tick in ("08:00", "11:00", "14:00", "17:00", "20:00", "22:00"):
        assert tick in scale_blocks[0]

    # 縦積みタイムラインの並び順: 06 浜名湖 -> 18 徳山 -> 12 住之江 -> 24 大村 -> 23 唐津(全終了)
    venue_blocks = [m.value for m in at.markdown if 'data-role="timeline-track"' in m.value]
    assert len(venue_blocks) == 5
    expected_headers = [
        "06 浜名湖（静岡県） / 第4日",
        "18 徳山（山口県） / 第1日",
        "12 住之江（大阪府） / 第2日",
        "24 大村（長崎県） / 第3日",
        "23 唐津（佐賀県） / 最終日",
    ]
    for block, expected_header in zip(venue_blocks, expected_headers, strict=True):
        assert expected_header in block
        assert 'data-role="timeline-bar"' in block
        assert 'data-role="timeline-now"' in block
        assert "left: 46.43%; width: 2px;" in block

    # XSS エスケープと色分けと全終了ミュートの確認
    assert "<img " not in venue_blocks[2]
    assert "&lt;img src=x onerror=alert(1)&gt; 住之江デイレース" in venue_blocks[2]
    assert "background: #f97316;" in venue_blocks[0]
    assert "background: #3b82f6;" in venue_blocks[1]
    assert "background: #9ca3af;" in venue_blocks[4]
    assert "opacity: 0.55;" in venue_blocks[4]
    assert "（終了）" in venue_blocks[4]

    # 右ボタンラベルとクリック時のモーダル起動確認
    assert at.button(key="venue_card_6").label == "🔥 かけ方を見る (1点)"
    assert at.button(key="venue_card_24").label == "かけ方を見る"
    at.button(key="venue_card_6").click().run(timeout=15)
    assert not at.exception
    assert not at.help
    dialogs = [child for child in at._tree[2].children.values() if getattr(child, "type", None) == "dialog"]
    assert len(dialogs) == 1
    assert dialogs[0].proto.dialog.title == "06 浜名湖 — 浜名湖デイカップ"


def _render_hot_order_app(tmp_path, monkeypatch, races, hot_keys):
    """races: (場, R, 締切の時, レース名)。現在時刻は 12:00 で、1行目を選んだ状態で当日モニタを描画する。"""
    today = "20261230"
    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"placeholder")
    pick = {"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.55, "odds": 2.2, "ev": 1.21}
    _write_jsonl(
        tmp_path / "predictions" / f"{today}.jsonl",
        [
            # captured_at のない行は通知対象外として読み飛ばされる
            {"day": today, "venue": v, "no": n, "captured_at": "2026-12-30T08:00:00+09:00", "picks": [pick]}
            for v, n in hot_keys
        ],
    )
    details = [
        RaceDetail(day=today, venue=v, no=n, title=title, deadline=datetime(2026, 12, 30, hour, tzinfo=JST))
        for v, n, hour, title in races
    ]
    monkeypatch.setattr("zeebra.dashboard._extract", lambda _path: "dummy-program")
    monkeypatch.setattr("zeebra.dashboard.parse_meetings", lambda _text, _day: ({}, details))

    def _app(data_dir_str):
        from datetime import datetime
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        import streamlit as st

        from zeebra.dashboard import _render_today

        original = st.dataframe

        def select_first_row(data, **kwargs):
            original(data, **kwargs)
            return SimpleNamespace(selection=SimpleNamespace(rows=[0]))

        with patch.object(st, "dataframe", select_first_row):
            _render_today(Path(data_dir_str), {}, now=datetime.fromisoformat("2026-12-30T12:00:00+09:00"))

    at = AppTest.from_function(_app, args=(str(tmp_path),)).run(timeout=15)
    assert not at.exception
    return at


def test_レース一覧はこれからのアツいレースを先頭にして選んだ行の詳細を出す(tmp_path, monkeypatch):
    races = [(23, 1, 13, "通常戦"), (23, 2, 14, "アツい戦"), (23, 3, 11, "終了アツ戦")]
    at = _render_hot_order_app(tmp_path, monkeypatch, races, [(23, 2), (23, 3)])

    table = next(d for d in at.dataframe if "注目EV" in d.value.columns)
    assert table.value["レース名"].to_list() == ["アツい戦", "通常戦", "終了アツ戦"]
    assert any(m.value == "#### 14:00 23 唐津 2R アツい戦" for m in at.markdown)


def test_選んだ行は並びが変わっても同じレースに付いていく():
    from zeebra.dashboard import _follow_selection

    before = [(23, 1), (23, 2), (24, 1)]
    after = [(24, 1), (23, 1), (23, 2)]

    assert _follow_selection([1], before, before) == [1]
    assert _follow_selection([1], before, after) == [2]
    assert _follow_selection([1], before, [(23, 1)]) == []
    assert _follow_selection([], before, after) == []
    assert _follow_selection([1], None, after) == [1]


def test_並びが変わる描画でも詳細は選んだレースのまま(tmp_path, monkeypatch):
    today = "20261230"
    (tmp_path / f"b{today[2:]}.lzh").write_bytes(b"placeholder")
    pick = {"kind": "単勝", "ticket": "1", "yen": 100, "prob": 0.55, "odds": 2.2, "ev": 1.21}
    pred = {"day": today, "venue": 23, "no": 2, "captured_at": "2026-12-30T08:00:00+09:00", "picks": [pick]}
    _write_jsonl(tmp_path / "predictions" / f"{today}.jsonl", [pred])
    races = [
        RaceDetail(day=today, venue=23, no=no, title=title, deadline=datetime(2026, 12, 30, hour, tzinfo=JST))
        for no, hour, title in ((1, 13, "通常戦"), (2, 14, "アツい戦"))
    ]
    monkeypatch.setattr("zeebra.dashboard._extract", lambda _path: "dummy-program")
    monkeypatch.setattr("zeebra.dashboard.parse_meetings", lambda _text, _day: ({}, races))

    def _app(data_dir_str):
        from datetime import datetime
        from pathlib import Path

        import streamlit as st

        from zeebra.dashboard import _render_today

        # 前回は締切順で先頭の「通常戦」を選んでいた。今回は「アツい戦」が先頭に来る
        st.session_state["today_races_order"] = [(23, 1), (23, 2)]
        st.session_state["today_races_table_all"] = {"selection": {"rows": [0], "columns": [], "cells": []}}
        _render_today(Path(data_dir_str), {}, now=datetime.fromisoformat("2026-12-30T12:00:00+09:00"))

    at = AppTest.from_function(_app, args=(str(tmp_path),)).run(timeout=15)

    assert not at.exception
    assert any(m.value == "#### 13:00 23 唐津 1R 通常戦" for m in at.markdown)


def test_開催場はこれからのアツいレースがある場を先頭にし全終了の場は下のまま(tmp_path, monkeypatch):
    races = [(22, 1, 10, "A早い"), (22, 2, 15, "A後"), (23, 1, 13, "B遅い"), (24, 1, 9, "C終了")]
    at = _render_hot_order_app(tmp_path, monkeypatch, races, [(23, 1), (24, 1)])

    cards = [m.value for m in at.markdown if 'id="venue-' in m.value]
    assert [card.split('id="venue-')[1].split('"')[0] for card in cards] == ["23", "22", "24"]


def test_サイドバーにテレボートを開くリンクを出す(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    links = [(e.proto.label, e.proto.url) for e in at.sidebar.get("link_button")]
    assert links == [("テレボートを開く", "https://ib.mbrace.or.jp/")]


def test_通知スイッチの操作でnotify_offが作られ_消える(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert at.toggle(key="notify_on").value is True
    at.toggle(key="notify_on").set_value(False).run(timeout=15)
    assert not at.exception
    assert (tmp_path / "notify_off").exists()
    assert at.toggle(key="notify_on").value is False
    at.toggle(key="notify_on").set_value(True).run(timeout=15)
    assert not at.exception
    assert not (tmp_path / "notify_off").exists()
    assert at.toggle(key="notify_on").value is True


def test_通知スイッチはファイルの状態を表示し_描画だけでは書き換えない(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))
    flag = tmp_path / "notify_off"
    flag.touch()
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert at.toggle(key="notify_on").value is False
    flag.unlink()
    at.run(timeout=15)
    assert at.toggle(key="notify_on").value is True
    assert not flag.exists()
    flag.touch()
    at.run(timeout=15)
    assert at.toggle(key="notify_on").value is False
    assert flag.exists()


def _today_data(data_dir, day, *, picks=True):
    """day のレース2件の予測と、1件目の結果を置く。"""
    pick = {"kind": "2連単", "ticket": "1-2", "yen": 300, "prob": 0.4, "odds": 4.0, "ev": 1.6}
    for venue in (1, 2):
        save_prediction(data_dir / "predictions", day, venue, 1, [0.5] + [0.1] * 5, [pick] if picks else [])
    (data_dir / "results").mkdir(exist_ok=True)
    result = {"venue": 1, "no": 1, "order": [1, 2, 3], "void": [], "payouts": {"2連単": {"1-2": 500}}}
    (data_dir / "results" / f"{day}.jsonl").write_text(json.dumps(result) + "\n")


def test_日次集計より新しい日の買い目を速報として足し_点数を説明する(tmp_path):
    _today_data(tmp_path, "20261231")

    daily_rows, picks_rows, notes = _with_provisional([_sample_daily_row(day="261230")], _sample_picks(), tmp_path)

    assert [row["day"] for row in daily_rows] == ["261230", "261231"]
    assert daily_rows[1]["live"]["back"] == 1500
    added = picks_rows[len(_sample_picks()) :]
    assert [(p["day"], p["venue"], p["back"]) for p in added if p["source"] == "live"] == [("261231", 1, 1500)]
    [note] = notes
    assert note == (
        "2026-12-31 は速報です: 買い目 2 点のうち 1 点が結果待ち。"
        "通知した買い目をレースごとの結果ページで精算した値で、どちらの検証ソースにも同じ数字が入ります。"
        "翌朝の日次集計で確定値に置き換わります。"
    )


def test_速報の日は日次再学習検証の集計にも同じ数字で足す(tmp_path):
    _today_data(tmp_path, "20261231")

    daily_rows, picks_rows, _ = _with_provisional([], [], tmp_path)

    [row] = _daily_dataframe(daily_rows).to_dict("records")
    for field in ("bets", "hits", "cost", "back"):
        assert row[f"ev_{field}"] == row[f"live_{field}"]
    assert (row["ev_bets"], row["ev_back"]) == (1, 1500)
    assert daily_rows[0]["ev_by_kind"] == daily_rows[0]["live_by_kind"]
    live, ev = ([p for p in picks_rows if p["source"] == source] for source in ("live", "ev"))
    assert ev == [{**p, "source": "ev"} for p in live] and len(live) == 1


def test_日次集計にある日は速報で足さない(tmp_path):
    _today_data(tmp_path, "20261231")
    rows = [_sample_daily_row(day="261231")]
    assert _with_provisional(rows, [], tmp_path) == (rows, [], [])


def test_買い目のない日は速報で足さない(tmp_path):
    _today_data(tmp_path, "20261231", picks=False)
    assert _with_provisional([], [], tmp_path) == ([], [], [])


def test_EV収支タブは日次集計がなくても当日の速報を表示する(tmp_path, monkeypatch):
    _today_data(tmp_path, "20261231")
    monkeypatch.setenv("ZEEBRA_DATA_DIR", str(tmp_path))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    assert any(c.value.startswith("2026-12-31 は速報です") for c in at.caption)
    assert ("払戻額", "1,500 円") in [(m.label, m.value) for m in at.metric]
