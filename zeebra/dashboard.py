"""zeebra のローカル・LAN 閲覧用 Streamlit ダッシュボード。

起動例: uv run python -m streamlit run zeebra/dashboard.py
全期間の .lzh は読み込まず、data/metrics/ の日次キャッシュと当日の番組表・JSONL だけを読む。
"""

import html
import json
import os
import re
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from zeebra.daily import format_day, load_jsonl, provisional_day
from zeebra.ev import load_odds
from zeebra.notify import KINDS, MIN_EV, MIN_PROB, notify_flag, set_notify
from zeebra.predictions import load_predictions
from zeebra.races import _extract
from zeebra.results import load_results
from zeebra.schedule import JST, notifiable
from zeebra.venue_info import VENUE_INFO, fetch_weather, parse_meetings

RULE_LABEL = f"通知ルール（2連単・2連複、確率{MIN_PROB:.0%}以上・EV>{MIN_EV}）"


def venue_label(venue):
    v = int(venue)
    info = VENUE_INFO.get(v)
    name = info[0] if info else str(v)
    return f"{v:02d} {name}"


def _data_dir():
    return Path(os.environ.get("ZEEBRA_DATA_DIR", "data"))


def _read_status(metrics_dir):
    path = Path(metrics_dir) / "status.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


@st.cache_data(ttl=60, show_spinner=False)
def _load_today_program(program_path_str, day, mtime_ns, size):
    path = Path(program_path_str)
    if not path.exists() or size == 0:
        return {}, [], None
    try:
        meetings, race_details = parse_meetings(_extract(path), day)
        return meetings, race_details, None
    except (subprocess.CalledProcessError, OSError) as err:
        return {}, [], f"番組表 ({path.name}) の展開に失敗しました: {err}"


def _today_program(data_dir, day):
    path = data_dir / f"b{day[2:]}.lzh"
    if not path.exists():
        return {}, [], None
    try:
        stat = path.stat()
    except OSError as err:
        return {}, [], f"番組表 ({path.name}) を読めませんでした: {err}"
    return _load_today_program(str(path), day, stat.st_mtime_ns, stat.st_size)


@st.cache_data(ttl=900, show_spinner=False)
def _load_venue_weather(venues_tuple):
    if not venues_tuple or os.environ.get("ZEEBRA_DISABLE_WEATHER") == "1":
        return {}
    return fetch_weather(venues_tuple)


def _format_weather(weather):
    if not weather:
        return None
    parts = []
    sky = " ".join(p for p in (weather.get("icon"), weather.get("label")) if p)
    if sky:
        parts.append(sky)
    temp_c = weather.get("temp_c")
    if temp_c is not None:
        parts.append(f"{temp_c:.1f}℃")
    wind_ms = weather.get("wind_ms")
    wind_dir = weather.get("wind_dir") or ""
    if wind_ms is not None:
        parts.append(f"風 {wind_dir} {wind_ms:.1f}m/s" if wind_dir else f"風 {wind_ms:.1f}m/s")
    return "  ".join(parts) if parts else None


@st.cache_data(ttl=60, show_spinner=False)
def _load_day_jsonl_records(path_str, mtime_ns, size, *, only_notifiable=True, required_key=None):
    path = Path(path_str)
    if not path.exists() or size == 0:
        return {}, 0
    records = {}
    all_keys = set()
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                    if required_key is not None and required_key not in row:
                        continue
                    day = row["day"][2:] if len(row["day"]) == 8 else row["day"]
                    key = (day, int(row["venue"]), int(row["no"]))
                    all_keys.add(key)
                    lead = int(row.get("lead_minutes", 5))
                    if only_notifiable and not notifiable(row, lead):
                        continue
                    records[key] = row
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
    except (OSError, UnicodeDecodeError):
        return {}, 0
    return records, len(all_keys)


def _today_records(directory, today, *, required_key=None):
    path = Path(directory) / f"{today}.jsonl"
    try:
        stat = path.stat()
    except OSError:
        return {}, 0
    return _load_day_jsonl_records(
        str(path), stat.st_mtime_ns, stat.st_size, only_notifiable=True, required_key=required_key
    )


def _weighted_rolling_mean(df, col, window_days):
    indexed = df.set_index("date").sort_index()
    valid = indexed[col].notna() & (indexed["races"] > 0)
    weights = indexed["races"].astype(float).where(valid, 0.0)
    values = indexed[col].astype(float).where(valid, 0.0)
    denom = weights.rolling(f"{window_days}D", min_periods=1).sum()
    return (values * weights).rolling(f"{window_days}D", min_periods=1).sum() / denom.where(denom > 0)


def _daily_dataframe(rows):
    if not rows:
        return pd.DataFrame()
    records = []
    for r in rows:
        ev = r.get("ev") or {}
        live = r.get("live") or {}
        full = r.get("full") or {}
        records.append(
            {
                "day": r["day"],
                "date": pd.to_datetime(format_day(r["day"])),
                "races": r.get("races", 0),
                "win_hit_rate": r.get("win_hit_rate"),
                "lane1_hit_rate": r.get("lane1_hit_rate"),
                "win_log_loss": r.get("win_log_loss"),
                "baseline_log_loss": r.get("baseline_log_loss"),
                "win_brier": r.get("win_brier"),
                "order_log_loss": r.get("order_log_loss"),
                "full_win_hit_rate": full.get("win_hit_rate"),
                "full_win_log_loss": full.get("win_log_loss"),
                "full_win_brier": full.get("win_brier"),
                "full_order_log_loss": full.get("order_log_loss"),
                "odds_races": r.get("odds_races", 0),
                "ev_bets": ev.get("bets", 0),
                "ev_hits": ev.get("hits", 0),
                "ev_cost": ev.get("cost", 0),
                "ev_back": ev.get("back", 0),
                "ev_profit": ev.get("back", 0) - ev.get("cost", 0),
                "live_races": r.get("live_races", 0),
                "live_win_log_loss": r.get("live_win_log_loss"),
                "live_win_hit_rate": r.get("live_win_hit_rate"),
                "live_brier": r.get("live_brier"),
                "live_bets": live.get("bets", 0),
                "live_hits": live.get("hits", 0),
                "live_cost": live.get("cost", 0),
                "live_back": live.get("back", 0),
                "live_profit": live.get("back", 0) - live.get("cost", 0),
                "train_end_day": r.get("train_end_day"),
                "train_races": r.get("train_races"),
            }
        )
    return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


def _aggregate_calibration(rows, key=None):
    buckets = {}
    for r in rows:
        src = r if key is None else (r.get(key) or {})
        for b in src.get("calibration") or []:
            bucket_key = (float(b["lo"]), float(b["hi"]))
            acc = buckets.setdefault(bucket_key, {"n": 0, "prob_sum": 0.0, "hit_sum": 0.0})
            acc["n"] += int(b["n"])
            acc["prob_sum"] += float(b["prob_sum"])
            acc["hit_sum"] += float(b["hit_sum"])
    out = []
    for (lo, hi), acc in sorted(buckets.items()):
        if acc["n"] == 0:
            continue
        label = f"{int(lo * 100)}〜{int(min(hi, 1.0) * 100)}%"
        out.append(
            {
                "帯": label,
                "件数": acc["n"],
                "予測平均": acc["prob_sum"] / acc["n"],
                "実際的中率": acc["hit_sum"] / acc["n"],
            }
        )
    return pd.DataFrame(out)


def _aggregate_by_kind(daily_rows, field):
    totals = {k: {"bets": 0, "hits": 0, "cost": 0, "back": 0} for k in KINDS}
    for r in daily_rows:
        for kind, bucket in (r.get(field) or {}).items():
            t = totals.setdefault(kind, {"bets": 0, "hits": 0, "cost": 0, "back": 0})
            for k in ("bets", "hits", "cost", "back"):
                t[k] += int(bucket.get(k, 0))
    out = []
    for kind, t in totals.items():
        if t["bets"] == 0:
            continue
        roi = t["back"] / t["cost"] if t["cost"] else 0.0
        out.append(
            {
                "券種": kind,
                "点数": t["bets"],
                "的中": t["hits"],
                "的中率": t["hits"] / t["bets"],
                "購入額": t["cost"],
                "払戻額": t["back"],
                "収支": t["back"] - t["cost"],
                "回収率": roi,
            }
        )
    return pd.DataFrame(out)


def _pick_margin(picks_df):
    if picks_df.empty:
        return 0.0
    grouped = picks_df.groupby(["day", "venue", "no"], as_index=False).agg(cost=("yen", "sum"), back=("back", "sum"))
    total_cost = grouped["cost"].sum()
    if total_cost == 0:
        return 0.0
    roi = grouped["back"].sum() / total_cost
    return float(1.96 * np.sqrt(((grouped["back"] - roi * grouped["cost"]) ** 2).sum()) / total_cost)


_MAX_DT = datetime.max.replace(tzinfo=JST)
_STYLE_FINISHED = "color: #888888; background-color: rgba(128, 128, 128, 0.12)"
_STYLE_HOT_SUPER = "background-color: rgba(255, 140, 0, 0.25); font-weight: 600"
_STYLE_HOT = "background-color: rgba(255, 193, 7, 0.18); font-weight: 600"


def _parse_page_deadline(day, page_deadline):
    if not page_deadline or not isinstance(page_deadline, str):
        return None
    day_str = f"20{day}" if len(str(day)) == 6 else str(day)
    try:
        return datetime.strptime(f"{day_str}{page_deadline.strip()}", "%Y%m%d%H:%M").replace(tzinfo=JST)
    except ValueError:
        return None


def _parse_iso_dt(value):
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=JST)
    except ValueError:
        return None


def _build_today_race_rows(race_details, meetings, odds_today, preds_today, now):
    """当日の全レース（番組表 + 番組表外の記録済み分）を統合し、予定を先・終了を下に時系列ソートして返す。"""
    today = now.strftime("%Y%m%d")
    detail_by_key = {(int(r.venue), int(r.no)): r for r in race_details}
    odds_by_key = {(int(v), int(n)): row for (_, v, n), row in odds_today.items()}
    preds_by_key = {(int(v), int(n)): row for (_, v, n), row in preds_today.items()}

    rows = []
    for venue, no in set(detail_by_key) | set(odds_by_key) | set(preds_by_key):
        detail = detail_by_key.get((venue, no))
        odds_row = odds_by_key.get((venue, no))
        pred_row = preds_by_key.get((venue, no))

        day_str = (
            (detail.day if detail and detail.day else None)
            or (pred_row.get("day") if pred_row else None)
            or (odds_row.get("day") if odds_row else None)
            or today
        )
        page_dt = _parse_page_deadline(day_str, pred_row.get("page_deadline") if pred_row else None)
        if page_dt is None and odds_row:
            page_dt = _parse_page_deadline(day_str, odds_row.get("page_deadline"))

        scheduled_dt = (
            detail.deadline
            if detail is not None
            else _parse_iso_dt(pred_row.get("scheduled_deadline") if pred_row else None)
            or _parse_iso_dt(odds_row.get("scheduled_deadline") if odds_row else None)
        )
        effective_deadline = (
            page_dt
            or scheduled_dt
            or _parse_iso_dt(pred_row.get("captured_at") if pred_row else None)
            or _parse_iso_dt(odds_row.get("captured_at") if odds_row else None)
        )
        deadline_str = effective_deadline.strftime("%H:%M") if effective_deadline is not None else "-"

        recorded = (venue, no) in odds_by_key or (venue, no) in preds_by_key
        finished = effective_deadline is not None and effective_deadline <= now

        picks = list(pred_row.get("picks") or []) if pred_row else []
        max_ev = max((float(p["ev"]) for p in picks), default=None)
        if max_ev is not None and max_ev >= 1.20:
            hot_level = "super"
        elif picks:
            hot_level = "hot"
        else:
            hot_level = ""

        raw_probs = pred_row.get("win_probs") if pred_row else None
        win_probs = [float(p) for p in raw_probs] if isinstance(raw_probs, list) and len(raw_probs) == 6 else None
        notified = bool(pred_row.get("notified")) if pred_row else False

        status_label = "終了" if finished else ("記録済" if recorded else "予定")
        if picks and max_ev is not None:
            flame = "🔥🔥" if hot_level == "super" else "🔥"
            ev_label = f"{flame} {max_ev:.2f} ({len(picks)}点)"
        else:
            ev_label = "-"

        meeting = meetings.get(venue)
        rows.append(
            {
                "venue": venue,
                "no": no,
                "deadline": effective_deadline,
                "deadline_str": deadline_str,
                "meeting_title": meeting.title if meeting else "",
                "race_title": detail.title if detail and detail.title else "",
                "recorded": recorded,
                "finished": finished,
                "picks": picks,
                "max_ev": max_ev,
                "hot_level": hot_level,
                "win_probs": win_probs,
                "notified": notified,
                "status_label": status_label,
                "ev_label": ev_label,
            }
        )

    rows.sort(key=lambda r: (r["finished"], r["deadline"] or _MAX_DT, r["venue"], r["no"]))
    return rows


def _style_today_races(display_df, meta_df):
    """終了レースをグレーアウトし、これからのアツいレースのみ暖色でハイライトする Styler を返す。"""
    display_clean = display_df.reset_index(drop=True)
    meta_clean = meta_df.reset_index(drop=True)

    def _row_style(row):
        idx = row.name
        if idx >= len(meta_clean):
            return [""] * len(row)
        if bool(meta_clean.loc[idx, "finished"]):
            css = _STYLE_FINISHED
        else:
            hot_level = meta_clean.loc[idx, "hot_level"]
            if hot_level == "super":
                css = _STYLE_HOT_SUPER
            elif hot_level == "hot":
                css = _STYLE_HOT
            else:
                css = ""
        return [css] * len(row)

    return display_clean.style.apply(_row_style, axis=1)


def _render_race_detail(race, weather_by_venue):
    title_part = f" {race['race_title']}" if race["race_title"] else ""
    with st.container(border=True):
        st.markdown(f"#### {race['deadline_str']} {venue_label(race['venue'])} {race['no']}R{title_part}")
        meta_parts = []
        if race["meeting_title"]:
            meta_parts.append(race["meeting_title"])
        weather_text = _format_weather(weather_by_venue.get(race["venue"]))
        if weather_text:
            meta_parts.append(weather_text)
        meta_parts.append(f"状態: {race['status_label']}")
        st.caption(" / ".join(meta_parts))

        st.markdown("**買い方（EV候補）**")
        picks = sorted(race["picks"], key=lambda p: -float(p["ev"]))
        if picks:
            detail_picks = [
                {
                    "券種": p["kind"],
                    "組": p["ticket"],
                    "金額": f"{int(p.get('yen', 100)):,}円",
                    "的中確率": f"{float(p['prob']):.1%}",
                    "締切前オッズ": f"{float(p['odds']):.2f}",
                    "EV": round(float(p["ev"]), 2),
                    "通知": "済" if race["notified"] else "-",
                }
                for p in picks
            ]
            st.dataframe(pd.DataFrame(detail_picks), hide_index=True, width="stretch")
            total_yen = sum(int(p.get("yen", 100)) for p in picks)
            st.caption(f"計 {total_yen:,}円（{len(picks)}点）")
        elif race["recorded"]:
            st.caption(f"{RULE_LABEL}を満たす買い目はありません（見送り推奨）。")
        else:
            st.caption("オッズ未記録（締切5分前に取得して買い目を計算します）。")

        if race["win_probs"]:
            st.markdown("**1着予測確率**")
            prob_df = pd.DataFrame(
                {
                    "号艇": [f"{i}号艇" for i in range(1, 7)],
                    "1着確率": [f"{p:.1%}" for p in race["win_probs"]],
                    "グラフ": [round(p * 100, 1) for p in race["win_probs"]],
                }
            )
            st.dataframe(
                prob_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "グラフ": st.column_config.ProgressColumn("割合", min_value=0.0, max_value=100.0, format="%.1f%%"),
                },
            )


def _format_race_betting(race):
    picks = sorted(race["picks"], key=lambda p: -float(p["ev"]))
    if picks:
        parts = []
        for p in picks:
            yen = int(p.get("yen", 100))
            sheets = yen // 100
            parts.append(f"{p['kind']} {p['ticket']} を{sheets}枚 ({yen:,}円)")
        return " / ".join(parts)
    if race["recorded"]:
        return "見送り"
    return "未記録（締切5分前に計算）"


def _show_venue_modal(venue, meeting, venue_races, weather):
    meeting_title = meeting.title if meeting and meeting.title else ""
    modal_title = f"{venue_label(venue)} — {meeting_title}" if meeting_title else venue_label(venue)

    @st.dialog(modal_title, width="large")
    def _dialog():
        sorted_races = sorted(venue_races, key=lambda r: (bool(r["finished"]), r["deadline"] or _MAX_DT, r["no"]))

        info = VENUE_INFO.get(int(venue))
        prefecture = info[1] if info else ""
        day_label = meeting.day_label if meeting and meeting.day_label else ""
        deadlines = [r["deadline"] for r in sorted_races if r.get("deadline") is not None]
        time_range = f"{min(deadlines).strftime('%H:%M')}〜{max(deadlines).strftime('%H:%M')}" if deadlines else ""
        recorded_count = sum(1 for r in sorted_races if r.get("recorded"))
        progress_text = f"進捗 {recorded_count}/{len(sorted_races)} R"
        weather_text = _format_weather(weather) or "天候: 取得不可"

        summary_parts = [p for p in (prefecture, day_label, time_range, progress_text, weather_text) if p]
        st.caption(" / ".join(summary_parts))

        st.markdown("### どこに何枚（現在の買い目）")
        upcoming_pick_items = []
        for r in sorted_races:
            if r["finished"]:
                continue
            for p in r["picks"]:
                ev_val = float(p["ev"])
                yen = int(p.get("yen", 100))
                sheets = yen // 100
                upcoming_pick_items.append(
                    (
                        (r["deadline"] or _MAX_DT, -ev_val, r["no"]),
                        yen,
                        sheets,
                        {
                            "R": r["no"],
                            "締切": r["deadline_str"],
                            "レース名": r["race_title"] or "-",
                            "券種": p["kind"],
                            "組": p["ticket"],
                            "枚数": f"{sheets}枚",
                            "金額": f"{yen:,}円",
                            "的中確率": f"{float(p['prob']):.1%}",
                            "オッズ": f"{float(p['odds']):.2f}",
                            "EV": round(ev_val, 2),
                            "通知": "済" if r["notified"] else "-",
                        },
                        {"finished": False, "hot_level": "super" if ev_val >= 1.20 else "hot"},
                    )
                )
        upcoming_pick_items.sort(key=lambda item: item[0])

        if upcoming_pick_items:
            total_bets = len(upcoming_pick_items)
            total_sheets = sum(item[2] for item in upcoming_pick_items)
            total_yen = sum(item[1] for item in upcoming_pick_items)
            k1, k2, k3 = st.columns(3)
            k1.metric("買い目点数", f"{total_bets}点", delta_color="off")
            k2.metric("合計枚数", f"{total_sheets}枚", delta_color="off")
            k3.metric("合計金額", f"{total_yen:,}円", delta_color="off")

            picks_df = pd.DataFrame([item[3] for item in upcoming_pick_items])
            picks_meta_df = pd.DataFrame([item[4] for item in upcoming_pick_items])
            picks_column_config = {
                "R": st.column_config.NumberColumn("R", width=44),
                "締切": st.column_config.TextColumn("締切", width=62),
                "レース名": st.column_config.TextColumn("レース名", width="medium"),
                "券種": st.column_config.TextColumn("券種", width=64),
                "組": st.column_config.TextColumn("組", width=64),
                "枚数": st.column_config.TextColumn("枚数", width=56),
                "金額": st.column_config.TextColumn("金額", width=72),
                "的中確率": st.column_config.TextColumn("的中確率", width=76),
                "オッズ": st.column_config.TextColumn("オッズ", width=66),
                "EV": st.column_config.NumberColumn("EV", width=56, format="%.2f"),
                "通知": st.column_config.TextColumn("通知", width=48),
            }
            st.dataframe(
                _style_today_races(picks_df, picks_meta_df),
                hide_index=True,
                width="stretch",
                column_config=picks_column_config,
            )
        else:
            has_recorded_upcoming = any(not r["finished"] and r["recorded"] for r in sorted_races)
            has_unrecorded_upcoming = any(not r["finished"] and not r["recorded"] for r in sorted_races)
            has_any_recorded = any(r["recorded"] for r in sorted_races)
            if has_recorded_upcoming or (has_any_recorded and not has_unrecorded_upcoming):
                st.info(f"現在の記録済みレースでは、{RULE_LABEL}を満たす買い目はありません（見送り推奨）。")
                if has_unrecorded_upcoming:
                    st.caption("未記録レースは各レース締切5分前に自動取得・計算します。")
            else:
                st.info("まだオッズ未記録のため買い目は未確定です（各レース締切5分前に自動取得・計算します）。")

        st.markdown("### 全レースと買い方")
        if sorted_races:
            all_races_df = pd.DataFrame(
                [
                    {
                        "R": r["no"],
                        "締切": r["deadline_str"],
                        "状態": r["status_label"],
                        "レース名": r["race_title"] or "-",
                        "かけ方": _format_race_betting(r),
                    }
                    for r in sorted_races
                ]
            )
            all_races_meta_df = pd.DataFrame(
                [{"finished": r["finished"], "hot_level": r["hot_level"]} for r in sorted_races]
            )
            all_races_column_config = {
                "R": st.column_config.NumberColumn("R", width=44),
                "締切": st.column_config.TextColumn("締切", width=62),
                "状態": st.column_config.TextColumn("状態", width=56),
                "レース名": st.column_config.TextColumn("レース名", width="medium"),
                "かけ方": st.column_config.TextColumn("かけ方", width="large"),
            }
            st.dataframe(
                _style_today_races(all_races_df, all_races_meta_df),
                hide_index=True,
                width="stretch",
                column_config=all_races_column_config,
                height=min(460, 38 * len(all_races_df) + 42),
            )
        else:
            st.caption("この開催場のレースデータはありません。")

        prob_races = [r for r in sorted_races if r["recorded"] and r.get("win_probs")]
        if prob_races:
            with st.expander("1着予測確率（記録済レース）", expanded=False):
                prob_rows = []
                for r in prob_races:
                    row_dict = {
                        "締切": r["deadline_str"],
                        "R": r["no"],
                        "レース名": r["race_title"] or "-",
                    }
                    for lane, prob in enumerate(r["win_probs"], start=1):
                        row_dict[f"{lane}号艇"] = f"{prob:.1%}"
                    prob_rows.append(row_dict)
                st.dataframe(pd.DataFrame(prob_rows), hide_index=True, width="stretch")

    _dialog()


_TIMELINE_AXIS_START_HOUR = 8
_TIMELINE_AXIS_END_HOUR = 22
_TIMELINE_SCALE_HOURS = (8, 11, 14, 17, 20, 22)
_BAR_COLOR_ACTIVE = "#3b82f6"
_BAR_COLOR_EV = "#f97316"
_BAR_COLOR_FINISHED = "#9ca3af"
_BAR_NOW_COLOR = "#ef4444"


def _timeline_bar_metrics(start_dt, end_dt, now_dt, axis_start_hour=8, axis_end_hour=22):
    """08:00〜22:00 軸上の開催時間バー位置と現在時刻ライン位置（%）を返す。"""
    ref_dt = start_dt or end_dt or now_dt
    if ref_dt is None:
        return {"left_pct": None, "width_pct": None, "now_pct": None}

    tz = ref_dt.tzinfo or JST
    day_start = datetime(ref_dt.year, ref_dt.month, ref_dt.day, 0, 0, tzinfo=tz)
    axis_start = day_start + timedelta(hours=axis_start_hour)
    axis_end = day_start + timedelta(hours=axis_end_hour)
    total_sec = (axis_end - axis_start).total_seconds()
    if total_sec <= 0:
        return {"left_pct": None, "width_pct": None, "now_pct": None}

    def _to_pct(dt):
        dt_aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=tz)
        return (dt_aware - axis_start).total_seconds() / total_sec * 100.0

    if start_dt is not None and end_dt is not None:
        raw_start = _to_pct(start_dt)
        raw_end = _to_pct(end_dt)
        if raw_end < raw_start:
            raw_start, raw_end = raw_end, raw_start
        clamped_start = max(0.0, min(100.0, raw_start))
        clamped_end = max(0.0, min(100.0, raw_end))
        width_pct = max(1.0, min(100.0, clamped_end - clamped_start))
        left_pct = max(0.0, min(clamped_start, 100.0 - width_pct))
    else:
        left_pct = None
        width_pct = None

    if now_dt is not None:
        raw_now = _to_pct(now_dt)
        now_pct = float(raw_now) if 0.0 <= raw_now <= 100.0 else None
    else:
        now_pct = None

    return {"left_pct": left_pct, "width_pct": width_pct, "now_pct": now_pct}


def _timeline_scale_header_html(
    *,
    axis_start_hour=_TIMELINE_AXIS_START_HOUR,
    axis_end_hour=_TIMELINE_AXIS_END_HOUR,
    ticks=_TIMELINE_SCALE_HOURS,
):
    span = axis_end_hour - axis_start_hour
    if span <= 0:
        return ""
    items = []
    for hour in ticks:
        pct = max(0.0, min(100.0, (hour - axis_start_hour) / span * 100.0))
        label = html.escape(f"{hour:02d}:00", quote=True)
        if pct <= 0.0:
            pos_style = "left: 0%;"
        elif pct >= 100.0:
            pos_style = "right: 0%;"
        else:
            pos_style = f"left: {pct:.2f}%; transform: translateX(-50%);"
        items.append(f'<span style="position: absolute; top: 0; {pos_style} white-space: nowrap;">{label}</span>')
    return (
        '<div data-role="timeline-scale" style="position: relative; height: 1.15rem; margin: 0 16px -4px 16px; '
        "font-size: 0.75rem; color: rgba(128, 128, 128, 0.85); "
        'border-bottom: 1px solid rgba(128, 128, 128, 0.18);">' + "".join(items) + "</div>"
    )


def _venue_card_html(
    *,
    title,
    venue_header,
    progress_text,
    time_range,
    weather_text,
    all_finished=False,
    has_upcoming_ev=False,
    bar_metrics=None,
):
    safe_title = html.escape(title, quote=True)
    safe_header = html.escape(venue_header, quote=True)
    safe_progress = html.escape(progress_text, quote=True)
    safe_time = html.escape(time_range, quote=True) if time_range else ""
    safe_weather = html.escape(weather_text, quote=True) if weather_text else "天候: 取得不可"

    wrapper_style = "opacity: 0.55; line-height: 1.45;" if all_finished else "line-height: 1.45;"
    badge_html = (
        '<span title="未終了のEV候補あり" style="flex-shrink: 0; font-size: 0.85rem; opacity: 0.9;">🔥</span>'
        if has_upcoming_ev and not all_finished
        else ""
    )

    line1 = (
        '<div style="display: flex; align-items: center; gap: 6px; margin-bottom: 4px;">'
        f'<div title="{safe_title}" style="font-weight: 700; font-size: 0.98rem; '
        'white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex: 1; min-width: 0;">'
        f"{safe_title}</div>"
        f"{badge_html}"
        "</div>"
    )

    finished_suffix = "（終了）" if all_finished else ""
    line2 = (
        '<div style="display: flex; justify-content: space-between; align-items: baseline; '
        'gap: 8px; margin-bottom: 4px; font-weight: 400; font-size: 0.88rem;">'
        '<span style="font-weight: 400; min-width: 0; overflow: hidden; text-overflow: ellipsis; '
        f'white-space: nowrap;">{safe_header}</span>'
        '<span style="font-weight: 400; font-size: 0.82rem; color: rgba(128, 128, 128, 0.9); '
        f'white-space: nowrap; flex-shrink: 0;">{safe_progress}{finished_suffix}</span>'
        "</div>"
    )

    line3_parts = []
    if safe_time:
        line3_parts.append(f"<span>{safe_time}</span>")
    line3_parts.append(f"<span>{safe_weather}</span>")
    line3 = (
        '<div style="display: flex; flex-wrap: wrap; align-items: baseline; column-gap: 10px; row-gap: 2px; '
        'font-weight: 400; font-size: 0.8rem; color: rgba(128, 128, 128, 0.9); margin-bottom: 8px;">'
        + "".join(line3_parts)
        + "</div>"
    )

    line4 = ""
    if bar_metrics is not None:
        left_pct = bar_metrics.get("left_pct")
        width_pct = bar_metrics.get("width_pct")
        now_pct = bar_metrics.get("now_pct")
        if all_finished:
            bar_color = _BAR_COLOR_FINISHED
        elif has_upcoming_ev:
            bar_color = _BAR_COLOR_EV
        else:
            bar_color = _BAR_COLOR_ACTIVE

        bar_parts = []
        if left_pct is not None and width_pct is not None:
            bar_title = html.escape(f"開催時間 {time_range}" if time_range else "開催時間", quote=True)
            bar_parts.append(
                f'<div data-role="timeline-bar" title="{bar_title}" '
                f'style="position: absolute; top: 0; bottom: 0; left: {left_pct:.2f}%; width: {width_pct:.2f}%; '
                f'background: {bar_color}; border-radius: 999px;"></div>'
            )
        if now_pct is not None:
            bar_parts.append(
                '<div data-role="timeline-now" title="現在時刻" '
                f'style="position: absolute; top: -2px; bottom: -2px; left: {now_pct:.2f}%; width: 2px; '
                f'background: {_BAR_NOW_COLOR}; transform: translateX(-50%); border-radius: 1px;"></div>'
            )
        line4 = (
            '<div data-role="timeline-track" style="position: relative; height: 9px; '
            'border-radius: 999px; background: rgba(128, 128, 128, 0.2); margin: 2px 0;">'
            + "".join(bar_parts)
            + "</div>"
        )

    return f'<div style="{wrapper_style}">{line1}{line2}{line3}{line4}</div>'


NEXT_DEADLINES = 3


def _next_deadline_cells(row, has_card, time_style):
    race = html.escape(f"{venue_label(row['venue'])} {row['no']}R {row['race_title']}".strip())
    if has_card:
        race = f'<a style="color: inherit;" href="#venue-{row["venue"]}">{race}</a>'
    if row["picks"]:
        status = row["ev_label"]
    else:
        status = "見送り" if row["recorded"] else "判定前"
    return (
        f'<span style="text-align: right; font-variant-numeric: tabular-nums; {time_style}">{row["deadline_str"]}</span>'
        '<div style="display: flex; flex-wrap: wrap; column-gap: 0.75rem; min-width: 0; overflow-wrap: anywhere;">'
        f"<span>{race}</span><span>{status}</span></div>"
    )


def _next_deadline_html(rows, card_venues):
    label = '<div style="font-size: 0.875rem;">次の締切</div>'
    if not rows:
        return f'{label}<div style="font-size: 2.25rem;">なし</div>'
    cells = "".join(
        _next_deadline_cells(row, row["venue"] in card_venues, "font-size: 1rem;" if i else "font-size: 2.25rem;")
        for i, row in enumerate(rows)
    )
    grid = "display: grid; grid-template-columns: max-content 1fr; column-gap: 0.75rem; align-items: baseline;"
    return f'{label}<div style="{grid}">{cells}</div>'


def _build_pick_entries(rows):
    pick_entries = []
    for row in rows:
        for p in row["picks"]:
            ev_val = float(p["ev"])
            pick_entries.append(
                (
                    (row["finished"], row["deadline"] or _MAX_DT, -ev_val, row["venue"], row["no"]),
                    {
                        "締切": row["deadline_str"],
                        "場": venue_label(row["venue"]),
                        "R": row["no"],
                        "レース名": row["race_title"] or "-",
                        "券種": p["kind"],
                        "組": p["ticket"],
                        "金額": f"{int(p.get('yen', 100)):,}円",
                        "確率": f"{float(p['prob']):.1%}",
                        "オッズ": f"{float(p['odds']):.2f}",
                        "EV": round(ev_val, 2),
                        "状態": row["status_label"],
                        "通知": "済" if row["notified"] else "-",
                    },
                    {"finished": row["finished"], "hot_level": "super" if ev_val >= 1.20 else "hot"},
                )
            )
    pick_entries.sort(key=lambda item: item[0])
    return pick_entries


REFRESH_SECONDS = 60
TELEBOAT_URL = "https://ib.mbrace.or.jp/"


def _follow_selection(rows, previous_keys, keys):
    """前回の並びでの選択行を、今回の並びでの同じレースの行に直す。なくなっていれば選択なし。"""
    if not rows or previous_keys is None:
        return rows
    key = previous_keys[rows[0]]
    return [keys.index(key)] if key in keys else []


@st.fragment(run_every=REFRESH_SECONDS)
def _render_today(data_dir, status, *, now=None):
    # 定期実行は最初の引数のまま呼び直されるので、now=None なら描くたびに現在時刻を取る
    if now is None:
        now = datetime.now(JST)
    today = now.strftime("%Y%m%d")
    today_short = today[2:]
    meetings, race_details, program_error = _today_program(data_dir, today)
    ordered_races = sorted(race_details, key=lambda r: (r.deadline, r.venue, r.no))
    odds_today, odds_total_races = _today_records(data_dir / "odds", today, required_key="odds")
    preds_today, preds_total_races = _today_records(data_dir / "predictions", today)
    today_rows = _build_today_race_rows(race_details, meetings, odds_today, preds_today, now)

    if program_error:
        st.warning(program_error)

    total_races = len(ordered_races)
    recorded_count = len(odds_today)
    remaining = [r for r in today_rows if not r["finished"] and not r["recorded"]]
    upcoming = [r for r in today_rows if not r["finished"]][:NEXT_DEADLINES]
    active_venues_set = set(meetings) | {r.venue for r in ordered_races}

    c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
    c1.metric("当日予定", f"{total_races} R" if total_races else "番組表なし")
    c2.metric("オッズ記録済", f"{recorded_count} R")
    c3.metric("残り予定", f"{len(remaining)} R")
    with c4:
        st.html(_next_deadline_html(upcoming, active_venues_set))

    if total_races:
        st.progress(
            min(recorded_count / total_races, 1.0), text=f"{format_day(today)} 進捗 {recorded_count}/{total_races} R"
        )

    excluded_notes = []
    if odds_total_races > len(odds_today):
        excluded_notes.append(f"オッズ通知対象外 {odds_total_races - len(odds_today)} R（全 {odds_total_races} R 中）")
    if preds_total_races > len(preds_today):
        excluded_notes.append(f"予測通知対象外 {preds_total_races - len(preds_today)} R（全 {preds_total_races} R 中）")
    if excluded_notes:
        st.caption("除外（早すぎ/締切後）: " + " / ".join(excluded_notes))

    if status.get("last_sync_at"):
        st.caption(
            f"最終同期: {status['last_sync_at']} / 最新成績日: {format_day(status['latest_result_day']) if status.get('latest_result_day') else '-'}"
        )
    else:
        st.info(
            "まだ日次評価キャッシュがありません。`uv run python -m zeebra daily` を実行すると精度・収支が表示されます。"
        )

    all_today_venues = active_venues_set | {r["venue"] for r in today_rows}

    weather_by_venue = _load_venue_weather(tuple(sorted(active_venues_set))) if active_venues_set else {}
    if active_venues_set:
        races_by_venue = {}
        for r in ordered_races:
            races_by_venue.setdefault(r.venue, []).append(r)
        rows_by_venue = {}
        for r in today_rows:
            rows_by_venue.setdefault(r["venue"], []).append(r)

        venue_bounds = {}
        for venue in active_venues_set:
            v_rows = rows_by_venue.get(venue, [])
            deadlines = [r["deadline"] for r in v_rows if r.get("deadline") is not None]
            if deadlines:
                venue_bounds[venue] = (min(deadlines), max(deadlines))
            else:
                venue_bounds[venue] = (None, None)

        def _venue_sort_key(venue):
            v_rows = rows_by_venue.get(venue, [])
            all_finished = bool(v_rows) and all(r["finished"] for r in v_rows)
            has_upcoming_hot = any(r["picks"] and not r["finished"] for r in v_rows)
            start_dt, _ = venue_bounds[venue]
            return (all_finished, not has_upcoming_hot, start_dt or _MAX_DT, venue)

        active_venues = sorted(active_venues_set, key=_venue_sort_key)

        st.subheader("本日の開催場")
        hdr_left, _hdr_right = st.columns([5.2, 1.3], vertical_alignment="center")
        with hdr_left:
            st.markdown(_timeline_scale_header_html(), unsafe_allow_html=True)

        for venue in active_venues:
            info = VENUE_INFO.get(venue)
            prefecture = info[1] if info else ""
            meeting = meetings.get(venue)
            day_label = meeting.day_label if meeting else ""
            meeting_title = meeting.title if meeting else ""
            v_races = races_by_venue.get(venue, [])
            v_rows = rows_by_venue.get(venue, [])
            v_all_finished = bool(v_rows) and all(r["finished"] for r in v_rows)
            v_upcoming_ev_count = sum(len(r["picks"]) for r in v_rows if not r["finished"])
            v_has_upcoming_ev = v_upcoming_ev_count > 0
            v_recorded = sum(1 for r in v_races if (today_short, venue, r.no) in odds_today)

            header = f"{venue_label(venue)}（{prefecture}）" if prefecture else venue_label(venue)
            if day_label:
                header = f"{header} / {day_label}"
            card_title = meeting_title or header
            progress_text = f"{v_recorded}/{len(v_races)} R"
            start_dt, end_dt = venue_bounds[venue]
            if start_dt is not None and end_dt is not None:
                time_range = f"{start_dt.strftime('%H:%M')}〜{end_dt.strftime('%H:%M')}"
            else:
                time_range = ""
            weather_text = _format_weather(weather_by_venue.get(venue))
            btn_label = f"🔥 かけ方を見る ({v_upcoming_ev_count}点)" if v_has_upcoming_ev else "かけ方を見る"
            bar_metrics = _timeline_bar_metrics(
                start_dt,
                end_dt,
                now,
                axis_start_hour=_TIMELINE_AXIS_START_HOUR,
                axis_end_hour=_TIMELINE_AXIS_END_HOUR,
            )

            with st.container(border=True):
                left_col, right_col = st.columns([5.2, 1.3], vertical_alignment="center")
                with left_col:
                    # scroll-margin-top は Streamlit の固定バーとカード内の余白の分
                    st.markdown(
                        f'<div id="venue-{venue}" style="scroll-margin-top: 6rem;">'
                        + _venue_card_html(
                            title=card_title,
                            venue_header=header,
                            progress_text=progress_text,
                            time_range=time_range,
                            weather_text=weather_text,
                            all_finished=v_all_finished,
                            has_upcoming_ev=v_has_upcoming_ev,
                            bar_metrics=bar_metrics,
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                with right_col:
                    if st.button(btn_label, key=f"venue_card_{venue}", width="stretch"):
                        _show_venue_modal(venue, meeting, v_rows, weather_by_venue.get(venue))

    pick_entries = _build_pick_entries(today_rows)
    if pick_entries:
        st.subheader("EV候補一覧")
        pick_display_df = pd.DataFrame([item[1] for item in pick_entries])
        pick_meta_df = pd.DataFrame([item[2] for item in pick_entries])
        st.dataframe(_style_today_races(pick_display_df, pick_meta_df), hide_index=True, width="stretch")
    elif preds_today:
        st.caption(f"{RULE_LABEL}を満たすEV候補はまだ出ていません。")

    st.subheader("本日のレース一覧")
    if all_today_venues:
        st.caption(
            f"全{len(all_today_venues)}場。これからのアツいレースを先頭に、ほかは締切時刻順（行クリックで1レース詳細）"
        )
    else:
        st.caption("全場。これからのアツいレースを先頭に、ほかは締切時刻順（行クリックで1レース詳細）")

    if not today_rows:
        st.caption("本日の番組表・予測データはまだありません。")
        return

    f1, f2 = st.columns(2)
    only_hot = f1.checkbox("アツいレースのみ", value=False)
    hide_finished = f2.checkbox("終了済みを隠す", value=False)

    filtered_rows = [
        r for r in today_rows if (not only_hot or bool(r["hot_level"])) and (not hide_finished or not r["finished"])
    ]
    filtered_rows.sort(key=lambda r: r["finished"] or not r["hot_level"])
    if not filtered_rows:
        st.caption("条件に一致するレースはありません。")
        return

    display_df = pd.DataFrame(
        [
            {
                "締切": r["deadline_str"],
                "場": venue_label(r["venue"]),
                "R": r["no"],
                "状態": r["status_label"],
                "レース名": r["race_title"] or "-",
                "注目EV": r["ev_label"],
            }
            for r in filtered_rows
        ]
    )
    meta_df = pd.DataFrame([{"finished": r["finished"], "hot_level": r["hot_level"]} for r in filtered_rows])
    styled = _style_today_races(display_df, meta_df)
    today_races_column_config = {
        "締切": st.column_config.TextColumn("締切", width=62),
        "場": st.column_config.TextColumn("場", width=96),
        "R": st.column_config.NumberColumn("R", width=44),
        "状態": st.column_config.TextColumn("状態", width=56),
        "レース名": st.column_config.TextColumn("レース名", width="large"),
        "注目EV": st.column_config.TextColumn("注目EV", width="medium"),
    }
    keys = [(r["venue"], r["no"]) for r in filtered_rows]
    # 表の選択は行の位置なので、並びが変わったら同じレースの位置に書き換える
    table_state = st.session_state.get("today_races_table_all")
    if table_state:
        selected = list(table_state["selection"]["rows"])
        followed = _follow_selection(selected, st.session_state.get("today_races_order"), keys)
        if followed != selected:
            st.session_state["today_races_table_all"] = {"selection": {"rows": followed, "columns": [], "cells": []}}
    st.session_state["today_races_order"] = keys

    event = st.dataframe(
        styled,
        hide_index=True,
        width="stretch",
        column_config=today_races_column_config,
        on_select="rerun",
        selection_mode="single-row",
        key="today_races_table_all",
        height=min(560, 38 * len(display_df) + 42),
    )

    selected_rows = event.selection.rows if event and getattr(event, "selection", None) else []
    if selected_rows and 0 <= selected_rows[0] < len(filtered_rows):
        _render_race_detail(filtered_rows[selected_rows[0]], weather_by_venue)
    else:
        st.caption("レース行をクリックすると、買い方・1着確率が表示されます。")


_ACCURACY_GUIDE_MD = """\
#### まず結論：どこを見れば「調子いいか」3秒でわかる？
- **「1着 log-loss」の下の差分（`vs 艇番平均`）がマイナス（緑の↓・小さいほど良い）** ならOK。ただ「どうせ1号艇が勝つ」と枠番の相場だけで予想するより、今のAIの方が賢い状態です。
- **下のキャリブレーション曲線が灰色の点線（y=x）の線上** に乗っていればOK。「勝率60%」と言ったレースで本当に6割前後勝っている状態なので、買い目選びの土台になる期待値（確率 × オッズ）を信用できます。

#### 各数字の意味
| 指標 | どっちが良い？ | ざっくり言うと（ボートレースの例え） |
| --- | --- | --- |
| **1着 log-loss** | **小さいほど◎** | **自信のハズし具合の採点**。「1号艇が80%で勝つ！」と自信満々に当てれば減点ごくわずか、逆に80%と言って外すと大減点。ただ「いつも1号艇」の基準より下がっていれば勝ち。 |
| **1着的中率** | **大きいほど◎** | 単純に「一番強いと思った艇が1着に来た割合」。分かりやすいけれど、回収率を上げるには当たった回数より **確率の正確さ** の方が大事。 |
| **Brier score** | **小さいほど◎** | **予想確率と実際の結果のズレの大きさ**。0 が神様レベルで、数字が小さいほど優秀。 |
| **3連単 log-loss** | **小さいほど◎** | 1〜3着の120通りを丸ごと当てる時の採点。2連単や3連単など複数艇を組み合わせる券種の確率がどれだけ信用できるかに直結。 |

#### キャリブレーション（答え合わせグラフ）の読み方
- **横軸**＝「AIの言い分（予測確率）」、**縦軸**＝「現実の結果（実際的中率）」。
- 青い線が灰色の点線（y=x）にぴったり重なるのが理想です（「勝率60%と予想した艇が、本当に10回中6回勝つ」状態）。
- 点線より **下** にある帯：AIが **自信過剰**（実際より勝率を高く見積もっているので買いすぎ注意）。
- 点線より **上** にある帯：AIが **控えめすぎ**（本当はもっと勝っているのに低めに見積もっている）。

#### `blind` と `full` の違い
- **`blind`（締切前・実運用）**: 展示タイム・風・波を見ないモデル。実際にオッズを取る締切前の時点で分かっている情報だけで予想するので、**実戦の成績・EV検証はこっち**を見ます。
- **`full`（展示・風波あり）**: レース後の公式結果に入っている展示タイム・風・波も使ったモデル。答え合わせの参考値です（情報が多いぶん、だいたい `blind` より少し優秀）。

#### よくある勘違い
- **「的中率が高い ＝ 儲かる」ではない**: イン有利のボートレースでは1号艇ばかり選べば誰でも半分近く当たりますが、オッズが安いので儲かりません。大事なのは確率の正確さ（log-loss とキャリブレーション）です。
- **「1日だけ数値が悪い ＝ AIが壊れた」ではない**: 強風や波乱続きの荒れ日は誰が予想しても外れます。1日ごとの上下ではなく、**7日移動平均と基準線（艇番基準）との差**を見て判断します。
- **「`full` の方が優秀なら `full` で買えばいいのに」ではない**: `full` が使っている展示・風波はレース後の公式結果データなので、締切前の購入時には使えません。実戦の判断基準はつねに `blind` です。
"""


def _render_accuracy_guide():
    with st.expander("サルでもわかる読み方講座（専門用語なし）", expanded=False):
        st.markdown(_ACCURACY_GUIDE_MD)


def _render_accuracy(daily_rows, df):
    if df.empty:
        st.info("まだ日次評価データがありません。`uv run python -m zeebra daily 30` を実行してください。")
        return

    min_d, max_d = df["date"].min().date(), df["date"].max().date()
    col_a, col_b = st.columns([2, 1])
    date_range = col_a.date_input("表示期間", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    window = col_b.slider("移動平均（日）", min_value=1, max_value=14, value=min(7, max(1, len(df))))

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        view_df = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)].copy()
        view_rows = [r for r in daily_rows if start <= pd.to_datetime(format_day(r["day"])).date() <= end]
    else:
        view_df, view_rows = df.copy(), daily_rows

    if view_df.empty:
        st.warning("選択した期間にデータがありません。")
        return

    view_df = view_df.sort_values("date").copy()
    has_full = bool(view_df["full_win_log_loss"].notna().any())
    model_label = st.radio(
        "評価モデル",
        ["blind（締切前・実運用）", "full（展示・風波あり）"],
        horizontal=True,
    )
    _render_accuracy_guide()
    is_full = model_label.startswith("full")
    if is_full and not has_full:
        st.info("full モデルの評価データがありません。uv run python -m zeebra daily を実行してください。")
        return

    if is_full:
        eval_df = view_df[view_df["full_win_log_loss"].notna()].copy()
        eval_rows = [r for r in view_rows if (r.get("full") or {}).get("win_log_loss") is not None]
        ll_col, hit_col = "full_win_log_loss", "full_win_hit_rate"
        brier_col, order_ll_col = "full_win_brier", "full_order_log_loss"
        cal_key, model_name = "full", "full"
    else:
        eval_df, eval_rows = view_df.copy(), view_rows
        ll_col, hit_col = "win_log_loss", "win_hit_rate"
        brier_col, order_ll_col = "win_brier", "order_log_loss"
        cal_key, model_name = None, "blind"

    weights = eval_df["races"].astype(float)
    total_races = int(weights.sum())
    if total_races == 0:
        st.warning("選択した期間に評価対象レースがありません。")
        return

    w_ll = float(np.average(eval_df[ll_col], weights=weights))
    w_base = float(np.average(eval_df["baseline_log_loss"], weights=weights))
    w_hit = float(np.average(eval_df[hit_col], weights=weights))
    w_lane1 = float(np.average(eval_df["lane1_hit_rate"], weights=weights))
    w_brier = float(np.average(eval_df[brier_col], weights=weights))
    w_order_ll = float(np.average(eval_df[order_ll_col], weights=weights))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("対象レース", f"{total_races:,}")
    c2.metric("1着 log-loss", f"{w_ll:.4f}", delta=f"{w_ll - w_base:+.4f} vs 艇番平均", delta_color="inverse")
    c3.metric("1着的中率", f"{w_hit:.1%}", delta=f"{(w_hit - w_lane1) * 100:+.1f}pt vs 1号艇")
    c4.metric("Brier score", f"{w_brier:.4f}")
    c5.metric("3連単 log-loss", f"{w_order_ll:.4f}")

    if is_full and eval_df["win_log_loss"].notna().all():
        w_blind_ll = float(np.average(eval_df["win_log_loss"], weights=weights))
        w_blind_hit = float(np.average(eval_df["win_hit_rate"], weights=weights))
        st.caption(
            f"vs blind（同期間 {len(eval_df)}日 / {total_races:,}R）: "
            f"1着 log-loss {w_ll - w_blind_ll:+.4f}（blind {w_blind_ll:.4f}） / "
            f"1着的中率 {(w_hit - w_blind_hit) * 100:+.1f}pt（blind {w_blind_hit:.1%}）"
        )

    eval_df["ll_ma"] = _weighted_rolling_mean(eval_df, ll_col, window).to_numpy()
    eval_df["base_ma"] = _weighted_rolling_mean(eval_df, "baseline_log_loss", window).to_numpy()
    eval_df["hit_ma"] = _weighted_rolling_mean(eval_df, hit_col, window).to_numpy()
    eval_df["lane1_ma"] = _weighted_rolling_mean(eval_df, "lane1_hit_rate", window).to_numpy()

    st.subheader(f"1着 log-loss 推移（{window}日移動平均）")
    ll_cols = [ll_col, "ll_ma", "base_ma"]
    ll_labels = {
        ll_col: f"日次 {model_name}",
        "ll_ma": f"{window}日平均 {model_name}",
        "base_ma": f"{window}日平均 艇番基準",
    }
    if not is_full and has_full:
        eval_df["full_ll_ma"] = _weighted_rolling_mean(eval_df, "full_win_log_loss", window).to_numpy()
        ll_cols.append("full_ll_ma")
        ll_labels["full_ll_ma"] = f"{window}日平均 full"
    ll_long = eval_df.melt(
        id_vars="date",
        value_vars=ll_cols,
        var_name="系列",
        value_name="log_loss",
    ).dropna(subset=["log_loss"])
    ll_long["系列"] = ll_long["系列"].map(ll_labels)
    daily_series = f"日次 {model_name}"
    chart_ll = (
        alt.Chart(ll_long)
        .mark_line(point=False)
        .encode(
            x=alt.X("date:T", title="日付"),
            y=alt.Y("log_loss:Q", title="log-loss（低いほど良い）", scale=alt.Scale(zero=False)),
            color=alt.Color("系列:N", title=""),
            strokeDash=alt.condition(alt.datum.系列 == daily_series, alt.value([2, 2]), alt.value([0])),
            tooltip=[alt.Tooltip("date:T", title="日付"), "系列:N", alt.Tooltip("log_loss:Q", format=".4f")],
        )
        .properties(height=280)
    )
    st.altair_chart(chart_ll, width="stretch")

    st.subheader(f"1着的中率 推移（{window}日移動平均）")
    hit_cols = ["hit_ma", "lane1_ma"]
    hit_labels = {"hit_ma": f"{window}日平均 {model_name}", "lane1_ma": f"{window}日平均 1号艇固定"}
    if not is_full and has_full:
        eval_df["full_hit_ma"] = _weighted_rolling_mean(eval_df, "full_win_hit_rate", window).to_numpy()
        hit_cols.append("full_hit_ma")
        hit_labels["full_hit_ma"] = f"{window}日平均 full"
    hit_long = eval_df.melt(
        id_vars="date",
        value_vars=hit_cols,
        var_name="系列",
        value_name="hit_rate",
    ).dropna(subset=["hit_rate"])
    hit_long["系列"] = hit_long["系列"].map(hit_labels)
    chart_hit = (
        alt.Chart(hit_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("date:T", title="日付"),
            y=alt.Y("hit_rate:Q", title="的中率", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
            color=alt.Color("系列:N", title=""),
            tooltip=[alt.Tooltip("date:T", title="日付"), "系列:N", alt.Tooltip("hit_rate:Q", format=".1%")],
        )
        .properties(height=250)
    )
    st.altair_chart(chart_hit, width="stretch")

    st.subheader("本命の予測確率 vs 実際的中率（キャリブレーション）")
    cal = _aggregate_calibration(eval_rows, key=cal_key)
    if not cal.empty:
        col1, col2 = st.columns([2, 1])
        diag = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
        line = alt.Chart(diag).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        pts = (
            alt.Chart(cal)
            .mark_line(point=True, color="#1f77b4")
            .encode(
                x=alt.X(
                    "予測平均:Q", title="予測確率の平均", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])
                ),
                y=alt.Y("実際的中率:Q", title="実際の1着率", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                tooltip=[
                    "帯:N",
                    alt.Tooltip("件数:Q", format=","),
                    alt.Tooltip("予測平均:Q", format=".1%"),
                    alt.Tooltip("実際的中率:Q", format=".1%"),
                ],
            )
        )
        col1.altair_chart((line + pts).properties(height=280), width="stretch")
        show_cal = cal.copy()
        show_cal["予測平均"] = show_cal["予測平均"].map(lambda v: f"{v:.1%}")
        show_cal["実際的中率"] = show_cal["実際的中率"].map(lambda v: f"{v:.1%}")
        col2.dataframe(show_cal, hide_index=True, width="stretch")

    live_df = view_df[view_df["live_races"] > 0]
    if not live_df.empty:
        st.subheader("保存済みライブ予測の精度（結果突合済）")
        show_live = live_df[["day", "live_races", "live_win_log_loss", "live_win_hit_rate", "live_brier"]].copy()
        show_live["day"] = show_live["day"].map(format_day)
        show_live["live_win_hit_rate"] = show_live["live_win_hit_rate"].map(
            lambda v: f"{v:.1%}" if pd.notna(v) else "-"
        )
        show_live.columns = ["日", "突合R", "log-loss", "的中率", "Brier"]
        st.dataframe(show_live, hide_index=True, width="stretch")


def _render_ev(daily_rows, df, picks_rows):
    options = ["保存済みライブ予測（record 時そのまま）", "日次再学習検証（ev と同条件）"]
    has_live_bets = not df.empty and int(df["live_bets"].sum()) > 0
    has_ev_bets = not df.empty and int(df["ev_bets"].sum()) > 0
    source_label = st.radio(
        "検証ソース",
        options=options,
        index=1 if (not has_live_bets and has_ev_bets) else 0,
        horizontal=True,
    )
    source = "live" if source_label.startswith("保存済み") else "ev"
    by_kind_field = "live_by_kind" if source == "live" else "ev_by_kind"
    cost_col = f"{source}_cost"
    back_col = f"{source}_back"
    bets_col = f"{source}_bets"
    hits_col = f"{source}_hits"

    picks_df = pd.DataFrame([p for p in picks_rows if p.get("source") == source])
    if df.empty or df[bets_col].sum() == 0:
        st.info("まだ精算済みの買い目がありません。`record` でオッズを記録し、翌日以降に `daily` を実行してください。")
        return

    bets_total = int(df[bets_col].sum())
    hits_total = int(df[hits_col].sum())
    cost_total = int(df[cost_col].sum())
    back_total = int(df[back_col].sum())
    profit_total = back_total - cost_total
    roi = back_total / cost_total if cost_total else 0.0

    picks_count = len(picks_df)
    if picks_count < bets_total:
        st.warning(
            f"精算明細 (picks.jsonl: {picks_count:,}件) が日次集計 (daily.jsonl: {bets_total:,}件) より少ないため、"
            "95%幅は計算できません。`uv run python -m zeebra daily` を再実行してください。"
        )
        margin_delta = "明細不足 (95%幅未計算)"
    else:
        if picks_count > bets_total:
            st.warning(
                f"精算明細 (picks.jsonl: {picks_count:,}件) と日次集計 (daily.jsonl: {bets_total:,}件) の件数が一致しません。"
            )
        margin = _pick_margin(picks_df)
        margin_delta = f"±{margin:.1%} (95%幅)"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("購入点数", f"{bets_total:,}")
    c2.metric(
        "的中数", f"{hits_total:,}", delta=f"{hits_total / bets_total:.1%}" if bets_total else "-", delta_color="off"
    )
    c3.metric("購入額", f"{cost_total:,} 円")
    c4.metric("払戻額", f"{back_total:,} 円", delta=f"{profit_total:+,} 円")
    c5.metric("回収率", f"{roi:.1%}", delta=margin_delta, delta_color="off")

    active = df[df[bets_col] > 0].copy()
    active["cum_profit"] = (active[back_col] - active[cost_col]).cumsum()
    active["cum_roi"] = active[back_col].cumsum() / active[cost_col].cumsum()

    st.subheader("累積収支")
    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="gray", strokeDash=[4, 4]).encode(y="y:Q")
    profit_chart = (
        alt.Chart(active)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "date:T",
                title="日付",
                axis=alt.Axis(format="%m/%d", tickCount={"interval": "day", "step": 1}, labelOverlap=True),
            ),
            y=alt.Y("cum_profit:Q", title="累積収支（円）"),
            tooltip=[
                alt.Tooltip("date:T", title="日付", format="%Y-%m-%d"),
                alt.Tooltip(f"{bets_col}:Q", title="点数", format=",d"),
                alt.Tooltip(f"{hits_col}:Q", title="的中数", format=",d"),
                alt.Tooltip(f"{cost_col}:Q", title="購入額（円）", format=",d"),
                alt.Tooltip(f"{back_col}:Q", title="払戻額（円）", format=",d"),
                alt.Tooltip("cum_profit:Q", title="累積収支", format="+,d"),
                alt.Tooltip("cum_roi:Q", title="累積ROI", format=".1%"),
            ],
        )
        .properties(height=250)
    )
    st.altair_chart(zero_line + profit_chart, width="stretch")

    st.subheader("券種別成績")
    kind_df = _aggregate_by_kind(daily_rows, by_kind_field)
    if not kind_df.empty:
        show_kind = kind_df.copy()
        show_kind["的中率"] = show_kind["的中率"].map(lambda v: f"{v:.1%}")
        show_kind["回収率"] = show_kind["回収率"].map(lambda v: f"{v:.1%}")
        st.dataframe(show_kind, hide_index=True, width="stretch")

    if not picks_df.empty:
        st.subheader("直近の精算明細")
        recent = picks_df.sort_values(["day", "venue", "no"], ascending=[False, True, True]).head(100).copy()
        recent["day"] = recent["day"].map(format_day)
        recent["venue"] = recent["venue"].map(venue_label)
        recent["結果"] = recent.apply(
            lambda r: "返還" if r.get("void") else ("的中" if r.get("hit") else "外れ"), axis=1
        )
        show_picks = recent[
            ["day", "venue", "no", "kind", "ticket", "prob", "odds", "ev", "order", "結果", "profit"]
        ].copy()
        show_picks["prob"] = show_picks["prob"].map(lambda v: f"{v:.1%}")
        show_picks["odds"] = show_picks["odds"].map(lambda v: f"{v:.2f}")
        show_picks.columns = ["日", "場", "R", "券種", "組", "確率", "オッズ", "EV", "着順", "結果", "収支"]
        st.dataframe(show_picks, hide_index=True, width="stretch")


def _with_provisional(daily_rows, picks_rows, data_dir):
    """日次集計より新しい日の買い目を速報として足し、(日次の行, 買い目の明細, 説明) を返す。"""
    daily_rows, picks_rows, notes = list(daily_rows), list(picks_rows), []
    latest = max((r["day"] for r in daily_rows), default="")
    for path in sorted((data_dir / "predictions").glob("*.jsonl")):
        day = path.stem
        if day[2:] <= latest:
            continue
        predictions, _ = _today_records(data_dir / "predictions", day)
        metric, picks, pending = provisional_day(day[2:], predictions, load_results(data_dir / "results", day))
        total = len(picks) + pending
        if not total:
            continue
        # 「日次再学習検証」の側は翌朝の daily まで再計算がないので、通知した買い目をそのまま入れる
        daily_rows.append({**metric, "ev": metric["live"], "ev_by_kind": metric["live_by_kind"]})
        picks_rows.extend(picks + [{**pick, "source": "ev"} for pick in picks])
        notes.append(
            f"{format_day(day)} は速報です: 買い目 {total} 点のうち {pending} 点が結果待ち。"
            "通知した買い目をレースごとの結果ページで精算した値で、どちらの検証ソースにも同じ数字が入ります。"
            "翌朝の日次集計で確定値に置き換わります。"
        )
    return daily_rows, picks_rows, notes


@st.fragment(run_every=REFRESH_SECONDS)
def _render_ev_live(data_dir):
    metrics_dir = data_dir / "metrics"
    daily_rows, picks_rows, notes = _with_provisional(
        load_jsonl(metrics_dir / "daily.jsonl"), load_jsonl(metrics_dir / "picks.jsonl"), data_dir
    )
    for note in notes:
        st.caption(note)
    _render_ev(daily_rows, _daily_dataframe(daily_rows), picks_rows)


_ARCHIVE_NAME_RE = re.compile(r"^([kb])(\d{6})\.lzh$")
_EV_TARGET_RACES = 1500


def _summarize_archive(data_dir, today=None):
    """data_dir の k*.lzh / b*.lzh をファイル名とサイズだけから集計する（中身は展開しない）。"""
    base = Path(data_dir)
    if today is None:
        today_date = datetime.now(JST).date()
    elif isinstance(today, datetime):
        today_date = today.date()
    else:
        today_date = today

    k_set = set()
    b_set = set()
    if base.exists():
        for path in base.iterdir():
            match = _ARCHIVE_NAME_RE.match(path.name)
            if not match:
                continue
            try:
                if not path.is_file() or path.stat().st_size <= 0:
                    continue
            except OSError:
                continue
            yymmdd = match.group(2)
            try:
                day = date(2000 + int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:6]))
            except ValueError:
                continue
            if match.group(1) == "k":
                k_set.add(day)
            else:
                b_set.add(day)

    k_days = sorted(k_set)
    b_days = sorted(b_set)
    span_days = len(k_days)
    months = span_days / 30.4375
    if k_days:
        start_day = k_days[0].isoformat()
        end_day = k_days[-1].isoformat()
        missing_k_in_span = (k_days[-1] - k_days[0]).days + 1 - span_days
    else:
        start_day = None
        end_day = None
        missing_k_in_span = 0

    unpaired_k = len(k_set - b_set)
    unpaired_b_past = sum(1 for d in b_set - k_set if d < today_date)
    has_today_program = today_date in b_set

    return {
        "k_days": k_days,
        "b_days": b_days,
        "span_days": span_days,
        "months": months,
        "start_day": start_day,
        "end_day": end_day,
        "missing_k_in_span": missing_k_in_span,
        "unpaired_k": unpaired_k,
        "unpaired_b_past": unpaired_b_past,
        "has_today_program": has_today_program,
    }


@st.cache_data(ttl=60, show_spinner=False)
def _count_recorded_races(data_dir_str):
    """(オッズ, 予測) の記録済みレース数を返す。読めないファイルがある側は None。"""
    data_dir = Path(data_dir_str)
    counts = []
    for load, name in ((load_odds, "odds"), (load_predictions, "predictions")):
        try:
            counts.append(len(load(data_dir / name)))
        except (OSError, UnicodeDecodeError):
            counts.append(None)
    return tuple(counts)


@st.fragment(run_every=REFRESH_SECONDS)
def _render_ops(data_dir, status, df):
    today = datetime.now(JST).date()
    archive = _summarize_archive(data_dir, today)

    k_days = archive["k_days"]
    b_days = archive["b_days"]
    span_days = archive["span_days"]
    if span_days > 0:
        span_value = f"約{archive['months']:.1f}ヶ月分"
        span_delta = f"{archive['start_day']}〜{archive['end_day']}（{span_days}日）"
    else:
        span_value = "なし"
        span_delta = "0日"

    k_set = set(k_days)
    b_set = set(b_days)
    if k_days:
        first_k, last_k = k_days[0], k_days[-1]
        overlap = sum(1 for d in b_set - k_set if first_k <= d <= last_k and d < today)
    else:
        overlap = 0
    missing_total = archive["missing_k_in_span"] + archive["unpaired_k"] + archive["unpaired_b_past"] - overlap

    today_program_label = "本日番組表あり" if archive["has_today_program"] else "本日番組表なし"
    if missing_total > 0:
        missing_delta = f"要確認 / {today_program_label}"
        missing_delta_color = "inverse"
    else:
        missing_delta = f"欠損なし / {today_program_label}"
        missing_delta_color = "off"

    odds_races, pred_races = _count_recorded_races(str(data_dir))
    odds_value = "読取不可" if odds_races is None else f"{odds_races:,} R"
    odds_delta = (
        "記録ファイルを確認"
        if odds_races is None
        else f"EV検証目安 {_EV_TARGET_RACES:,}R の {odds_races / _EV_TARGET_RACES:.1%}"
    )
    pred_value = "読取不可" if pred_races is None else f"{pred_races:,} R"
    live_matched = int(df["live_races"].sum()) if not df.empty and "live_races" in df.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("学習データ期間", span_value, delta=span_delta, delta_color="off")
    c2.metric(
        "成績 / 番組表の欠損",
        f"{missing_total} 日",
        delta=missing_delta,
        delta_color=missing_delta_color,
        delta_arrow="off",
    )
    c3.metric(
        "オッズ記録済R",
        odds_value,
        delta=odds_delta,
        delta_color="off",
    )
    c4.metric(
        "ライブ予測記録済R",
        pred_value,
        delta=f"結果突合済 {live_matched:,} R",
        delta_color="off",
    )

    if missing_total > 0:
        unpaired_total = archive["unpaired_k"] + archive["unpaired_b_past"]
        st.warning(
            f"成績・番組表に欠損があります（計 {missing_total} 日）: "
            f"期間内欠損 k {archive['missing_k_in_span']}日 / "
            f"片方のみ {unpaired_total}日（kのみ {archive['unpaired_k']}日・過去bのみ {archive['unpaired_b_past']}日） / "
            f"{today_program_label}"
        )

    b_suffix = "（当日分含む）" if archive["has_today_program"] else ""
    st.caption(f"ファイル数: 成績 k {len(k_days):,}件 / 番組表 b {len(b_days):,}件{b_suffix}")

    if status:
        st.subheader("最終同期ステータス")
        st.json(status)

    if not df.empty:
        st.subheader("日次メトリクス一覧")
        cols = [
            "day",
            "races",
            "odds_races",
            "live_races",
            "win_log_loss",
            "baseline_log_loss",
            "win_hit_rate",
            "ev_cost",
            "ev_back",
            "ev_profit",
        ]
        headers = [
            "日",
            "成績R",
            "オッズR",
            "予測R",
            "log-loss",
            "基準LL",
            "1着的中率",
            "EV購入",
            "EV払戻",
            "EV収支",
        ]
        if df["full_win_log_loss"].notna().any():
            idx = cols.index("baseline_log_loss")
            cols.insert(idx, "full_win_log_loss")
            headers.insert(idx, "full LL")
        show = df[cols].sort_values("day", ascending=False).copy()
        show["day"] = show["day"].map(format_day)
        show["win_hit_rate"] = show["win_hit_rate"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "-")
        show.columns = headers
        st.dataframe(show, hide_index=True, width="stretch")


def _apply_notify_toggle(data_dir):
    set_notify(data_dir, st.session_state["notify_on"])


def _render_notify_toggle(data_dir):
    # 表示のたびにファイルの状態へ合わせる（CLI や別の画面での切り替えを映す）
    st.session_state["notify_on"] = not notify_flag(data_dir).exists()
    st.sidebar.toggle(
        "Discord 通知",
        key="notify_on",
        on_change=_apply_notify_toggle,
        args=(data_dir,),
        help="オフのあいだもオッズの記録と予測は続く",
    )


# shortcut: 端末の時計で表示する。端末の時計がずれていれば表示もずれる。ずれが問題になったらサーバーの時刻との差を渡す
_CLOCK_SVG = (
    """
  <svg viewBox="0 0 100 100" width="96" height="96" role="img" aria-label="日本時間の時計"
       fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
    <circle cx="50" cy="50" r="47"/>
"""
    + "".join(f'<line x1="50" y1="6" x2="50" y2="12" transform="rotate({i * 30} 50 50)"/>' for i in range(12))
    + """
    <line data-hand="hour" x1="50" y1="50" x2="50" y2="28" stroke-width="5"/>
    <line data-hand="minute" x1="50" y1="50" x2="50" y2="17" stroke-width="3"/>
    <line data-hand="second" x1="50" y1="50" x2="50" y2="11" stroke="#e03131" stroke-width="1.5"/>
  </svg>
"""
)
# st.html の無害化は SVG と、タグを含むように見える script を消すので、「<」を逃がして script から差し込む
_CLOCK_HTML = """
<div id="zeebra-clock" style="display: flex; align-items: center; gap: 1rem">
  <span data-digital style="font-size: 1.75rem; font-variant-numeric: tabular-nums">--:--:-- JST</span>
</div>
<script>
(() => {
  clearTimeout(window.zeebraClockTimer);
  const face = document.getElementById("zeebra-clock");
  face.querySelector("svg")?.remove();
  face.insertAdjacentHTML("afterbegin", __SVG__);
  const tick = () => {
    const clock = document.getElementById("zeebra-clock");
    if (!clock) return;
    const jst = new Date(Date.now() + 9 * 3600 * 1000);
    const h = jst.getUTCHours(), m = jst.getUTCMinutes(), s = jst.getUTCSeconds();
    const angles = { hour: ((h % 12) + m / 60) * 30, minute: (m + s / 60) * 6, second: s * 6 };
    for (const [hand, angle] of Object.entries(angles)) {
      clock.querySelector(`[data-hand="${hand}"]`).setAttribute("transform", `rotate(${angle} 50 50)`);
    }
    const digits = [h, m, s].map((v) => String(v).padStart(2, "0")).join(":");
    clock.querySelector("[data-digital]").textContent = `${digits} JST`;
    // setInterval だと秒の変わり目から最大1秒遅れて見える
    window.zeebraClockTimer = setTimeout(tick, 1000 - (Date.now() % 1000));
  };
  tick();
})();
</script>
""".replace("__SVG__", json.dumps(_CLOCK_SVG).replace("<", "\\u003c"))


def _render_clock():
    st.html(_CLOCK_HTML, unsafe_allow_javascript=True)


def main():
    st.set_page_config(page_title="zeebra ダッシュボード", layout="wide")
    data_dir = _data_dir()
    metrics_dir = data_dir / "metrics"
    status = _read_status(metrics_dir)
    daily_rows = load_jsonl(metrics_dir / "daily.jsonl")
    df = _daily_dataframe(daily_rows)

    _render_clock()
    st.title("zeebra モニタ")
    _render_notify_toggle(data_dir)
    if st.sidebar.button("再読み込み"):
        st.cache_data.clear()
        st.rerun()
    st.sidebar.link_button("テレボートを開く", TELEBOAT_URL, help="公式の投票サイトのログイン画面を新しいタブで開く")
    st.sidebar.caption(f"データ: `{data_dir}`")
    if status.get("latest_result_day"):
        st.sidebar.caption(f"最新成績日: {format_day(status['latest_result_day'])}")
    st.sidebar.caption("運用メモ: 舟券購入は行わない検証モニタ。")

    tab_today, tab_acc, tab_ev, tab_ops = st.tabs(["当日モニタ", "ML精度推移", "EV・収支", "運用・ログ"])
    with tab_today:
        _render_today(data_dir, status)
    with tab_acc:
        _render_accuracy(daily_rows, df)
    with tab_ev:
        _render_ev_live(data_dir)
    with tab_ops:
        _render_ops(data_dir, status, df)


if __name__ == "__main__":
    main()
