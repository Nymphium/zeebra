"""zeebra のローカル・LAN 閲覧用 Streamlit ダッシュボード。

起動例: uv run python -m streamlit run zeebra/dashboard.py
全期間の .lzh は読み込まず、data/metrics/ の日次キャッシュと当日の番組表・JSONL だけを読む。
"""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from zeebra.daily import format_day, load_jsonl
from zeebra.notify import KINDS
from zeebra.races import _extract
from zeebra.schedule import JST, notifiable
from zeebra.venue_info import VENUE_INFO, fetch_weather, parse_meetings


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
    except OSError:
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


def _render_today(data_dir, status):
    now = datetime.now(JST)
    today = now.strftime("%Y%m%d")
    today_short = today[2:]
    meetings, race_details, program_error = _today_program(data_dir, today)
    ordered_races = sorted(race_details, key=lambda r: (r.deadline, r.venue, r.no))
    odds_today, odds_total_races = _today_records(data_dir / "odds", today, required_key="odds")
    preds_today, preds_total_races = _today_records(data_dir / "predictions", today)

    if program_error:
        st.warning(program_error)

    total_races = len(ordered_races)
    recorded_count = len(odds_today)
    remaining = [r for r in ordered_races if r.deadline > now and (today_short, r.venue, r.no) not in odds_today]
    if remaining:
        nxt = remaining[0]
        title_part = f" {nxt.title}" if nxt.title else ""
        next_deadline = f"{nxt.deadline.strftime('%H:%M')} ({venue_label(nxt.venue)} {nxt.no}R{title_part})"
    else:
        next_deadline = "なし"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("当日予定", f"{total_races} R" if total_races else "番組表なし")
    c2.metric("オッズ記録済", f"{recorded_count} R")
    c3.metric("残り予定", f"{len(remaining)} R")
    c4.metric("次の締切", next_deadline)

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

    active_venues = sorted(set(meetings) | {r.venue for r in ordered_races})
    if active_venues:
        weather_by_venue = _load_venue_weather(tuple(active_venues))
        races_by_venue = {}
        for r in ordered_races:
            races_by_venue.setdefault(r.venue, []).append(r)

        st.subheader("本日の開催場")
        for i in range(0, len(active_venues), 3):
            cols = st.columns(3)
            for col, venue in zip(cols, active_venues[i : i + 3]):
                info = VENUE_INFO.get(venue)
                prefecture = info[1] if info else ""
                meeting = meetings.get(venue)
                day_label = meeting.day_label if meeting else ""
                meeting_title = meeting.title if meeting else ""
                v_races = races_by_venue.get(venue, [])
                v_recorded = sum(1 for r in v_races if (today_short, venue, r.no) in odds_today)

                header = f"{venue_label(venue)}（{prefecture}）" if prefecture else venue_label(venue)
                if day_label:
                    header = f"{header} / {day_label}"

                with col, st.container(border=True):
                    st.markdown(f"**{header}**")
                    if meeting_title:
                        st.markdown(meeting_title)
                    if v_races:
                        first_t = v_races[0].deadline.strftime("%H:%M")
                        last_t = v_races[-1].deadline.strftime("%H:%M")
                        st.caption(f"{first_t} 〜 {last_t} / {v_recorded}/{len(v_races)} R")
                    else:
                        st.caption(f"{v_recorded}/0 R")
                    weather_text = _format_weather(weather_by_venue.get(venue))
                    if weather_text:
                        st.markdown(weather_text)
                    else:
                        st.caption("天候: 取得不可")

    upcoming = [r for r in ordered_races if r.deadline > now]
    if upcoming:
        st.subheader("これからのレース（直近12件）")
        upcoming_rows = [
            {
                "締切": r.deadline.strftime("%H:%M"),
                "場": venue_label(r.venue),
                "R": r.no,
                "レース名": r.title or "-",
                "状態": "記録済" if (today_short, r.venue, r.no) in odds_today else "予定",
            }
            for r in upcoming[:12]
        ]
        st.dataframe(pd.DataFrame(upcoming_rows), hide_index=True, width="stretch")

    st.subheader("当日のライブ予測・EV候補")
    if not preds_today:
        st.caption("当日の予測ログ（data/predictions/）はまだありません。")
        return

    race_titles = {(r.venue, r.no): r.title for r in ordered_races}
    pick_rows, race_rows = [], []
    for (_, venue, no), pred in sorted(
        preds_today.items(), key=lambda kv: (kv[1].get("captured_at", ""), kv[0][1], kv[0][2]), reverse=True
    ):
        probs = pred.get("win_probs") or []
        top_boat = int(np.argmax(probs)) + 1 if len(probs) == 6 else None
        top_prob = max(probs) if len(probs) == 6 else None
        deadline = pred.get("page_deadline") or (pred.get("scheduled_deadline") or "")[11:16]
        race_title = race_titles.get((venue, no)) or "-"
        race_rows.append(
            {
                "取得時刻": (pred.get("captured_at") or "")[11:19],
                "場": venue_label(venue),
                "R": no,
                "レース名": race_title,
                "締切": deadline,
                "本命": f"{top_boat}号艇" if top_boat else "-",
                "1着予測": f"{top_prob:.1%}" if top_prob is not None else "-",
                "候補数": len(pred.get("picks") or []),
                "通知": "済" if pred.get("notified") else "-",
            }
        )
        for p in pred.get("picks") or []:
            pick_rows.append(
                {
                    "取得時刻": (pred.get("captured_at") or "")[11:19],
                    "場": venue_label(venue),
                    "R": no,
                    "レース名": race_title,
                    "締切": deadline,
                    "券種": p["kind"],
                    "組": p["ticket"],
                    "確率": f"{p['prob']:.1%}",
                    "オッズ": f"{p['odds']:.2f}",
                    "EV": round(float(p["ev"]), 2),
                    "通知": "済" if pred.get("notified") else "-",
                }
            )

    if pick_rows:
        st.markdown("**EV候補一覧**")
        st.dataframe(pd.DataFrame(pick_rows), hide_index=True, width="stretch")
    else:
        st.caption("通知ルール（確率10%以上・EV>1.05）を満たす候補はまだ出ていません。")

    st.markdown("**記録済みレース（最新順）**")
    st.dataframe(pd.DataFrame(race_rows).head(50), hide_index=True, width="stretch")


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
            x=alt.X("date:T", title="日付"),
            y=alt.Y("cum_profit:Q", title="累積収支（円）"),
            tooltip=[
                alt.Tooltip("date:T", title="日付"),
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


def _render_ops(data_dir, status, df):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("成績ファイル (k*.lzh)", len(list(data_dir.glob("k*.lzh"))))
    c2.metric("番組表 (b*.lzh)", len(list(data_dir.glob("b*.lzh"))))
    c3.metric("オッズ記録済R", status.get("odds_races", 0))
    c4.metric("ライブ予測記録済R", status.get("prediction_races", 0))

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


def main():
    st.set_page_config(page_title="zeebra ダッシュボード", layout="wide")
    data_dir = _data_dir()
    metrics_dir = data_dir / "metrics"
    status = _read_status(metrics_dir)
    daily_rows = load_jsonl(metrics_dir / "daily.jsonl")
    picks_rows = load_jsonl(metrics_dir / "picks.jsonl")
    df = _daily_dataframe(daily_rows)

    st.title("zeebra モニタ")
    if st.sidebar.button("再読み込み"):
        st.cache_data.clear()
        st.rerun()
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
        _render_ev(daily_rows, df, picks_rows)
    with tab_ops:
        _render_ops(data_dir, status, df)


if __name__ == "__main__":
    main()
