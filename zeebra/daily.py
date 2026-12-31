"""日次の結果取得・予測精度評価・キャッシュ保存をまとめて扱う。"""

import json
import tempfile
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from zeebra.ev import load_odds, summarize
from zeebra.model import fit, log_loss
from zeebra.notify import KINDS, RULE, fit_notifier, race_picks
from zeebra.predictions import load_predictions
from zeebra.races import load
from zeebra.schedule import JST
from zeebra.tickets import ORDERS

CALIBRATION_EDGES = ((0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01))
_ORDER_INDEX = {order: i for i, order in enumerate(ORDERS)}


def _atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(data)
        tmp_path.replace(path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(path, text):
    _atomic_write_bytes(path, text.encode("utf-8"))


def _write_jsonl(path, rows):
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    _atomic_write_text(path, text)


def load_jsonl(path):
    """JSONL ファイルの各行を辞書リストとして読む。存在しない・壊れた行はスキップする。"""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def fetch_recent(days, data_dir=Path("data"), today=None, opener=urllib.request.urlopen, sleep=time.sleep):
    """昨日から days 日遡って、手元にない番組表(B)と成績(K)を取得する。404 と一時エラーはスキップする。"""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    today = today or datetime.now(JST).date()
    downloaded, missing, errors = [], [], []
    for back in range(1, days + 1):
        day = today - timedelta(days=back)
        for kind in "KB":
            name = f"{kind.lower()}{day:%y%m%d}.lzh"
            path = data_dir / name
            if path.exists() and path.stat().st_size > 0:
                continue
            url = f"https://www1.mbrace.or.jp/od2/{kind}/{day:%Y%m}/{name}"
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with opener(request, timeout=60) as response:
                    body = response.read()
                if not body:
                    missing.append(name)
                else:
                    _atomic_write_bytes(path, body)
                    downloaded.append(name)
                    print(name, flush=True)
            except urllib.error.HTTPError as err:
                if err.code == 404:
                    missing.append(name)
                    print(f"skip {name}: 404 not published", flush=True)
                else:
                    errors.append(f"{name}: HTTP {err.code}")
                    print(f"error {name}: HTTP {err.code}", flush=True)
            except Exception as err:  # noqa: BLE001 - 一時的な通信エラーでも他の日・ファイルの同期を続ける
                msg = f"{type(err).__name__}: {' '.join(str(err).split())}"
                errors.append(f"{name}: {msg}")
                print(f"error {name}: {msg}", flush=True)
            sleep(1)
    return {"downloaded": downloaded, "missing": missing, "errors": errors}


def brier_score(probs, hit):
    """多クラス Brier score（1着確率と one-hot 正解の二乗誤差和の平均）。"""
    onehot = np.zeros_like(probs, dtype=float)
    onehot[np.arange(len(hit)), hit] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def calibration_bins(probs, hit):
    """本命の予測確率帯ごとの件数・予測確率和・的中数和を返す（複数日の正確な合算用）。"""
    best = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == hit).astype(float)
    bins = []
    for lo, hi in CALIBRATION_EDGES:
        mask = (best >= lo) & (best < hi)
        bins.append(
            {
                "lo": lo,
                "hi": hi,
                "n": int(mask.sum()),
                "prob_sum": float(best[mask].sum()),
                "hit_sum": float(correct[mask].sum()),
            }
        )
    return bins


def _order_log_loss(orders, races):
    idx = np.array([_ORDER_INDEX[r.order] for r in races])
    p = np.clip(orders[np.arange(len(races)), idx], 1e-12, 1.0)
    return float(-np.log(p).mean())


def _pick_rows(day, race, picks, source):
    """1レース分の買い目を精算し、買い目ごとの記録リストを返す。

    返還艇を含む買い目は購入額が戻るだけで、的中には数えない。
    shortcut: 特払い(的中者なし)は払戻0とみなす。ev.settle_picks と同じ扱い。
    """
    rows = []
    for pick in picks:
        ticket = tuple(map(int, pick["ticket"].split("-")))
        is_void = bool(race.void.intersection(ticket))
        yen = int(pick["yen"])
        payout_per_100 = race.payouts.get(pick["kind"], {}).get(ticket, 0)
        if is_void:
            hit, back = False, yen
        elif payout_per_100:
            hit, back = True, payout_per_100 * yen // 100
        else:
            hit, back = False, 0
        rows.append(
            {
                "day": day,
                "source": source,
                "venue": race.venue,
                "no": race.no,
                "kind": pick["kind"],
                "ticket": pick["ticket"],
                "yen": yen,
                "prob": round(float(pick["prob"]), 6),
                "odds": float(pick["odds"]),
                "ev": round(float(pick["ev"]), 4),
                "order": "-".join(map(str, race.order)),
                "void": is_void,
                "hit": hit,
                "back": back,
                "profit": back - yen,
            }
        )
    return rows


def _race_totals(rows):
    return (
        len(rows),
        sum(int(r["hit"]) for r in rows),
        sum(r["yen"] for r in rows),
        sum(r["back"] for r in rows),
    )


def _empty_by_kind():
    return {kind: {"bets": 0, "hits": 0, "cost": 0, "back": 0} for kind in KINDS}


def _tally_by_kind(pick_rows):
    by_kind = _empty_by_kind()
    for row in pick_rows:
        bucket = by_kind.setdefault(row["kind"], {"bets": 0, "hits": 0, "cost": 0, "back": 0})
        bucket["bets"] += 1
        bucket["hits"] += int(row["hit"])
        bucket["cost"] += int(row["yen"])
        bucket["back"] += int(row["back"])
    return by_kind


def provisional_day(day, predictions, results):
    """当日ぶんの速報。結果のあるレースの買い目を精算し、(日次の行, 買い目の明細, 結果待ちの点数) を返す。

    day は YYMMDD。predictions は (day, 場, レース) → 予測の行、results は (場, レース) → 結果の行。
    """
    totals, pick_rows, pending = [], [], 0
    for (pred_day, venue, no), pred in sorted(predictions.items()):
        picks = pred.get("picks") or []
        if pred_day != day or not picks:
            continue
        result = results.get((venue, no))
        if result is None:
            pending += len(picks)
            continue
        race = SimpleNamespace(
            venue=venue,
            no=no,
            order=tuple(result["order"]),
            void=frozenset(result["void"]),
            payouts={
                kind: {tuple(map(int, ticket.split("-"))): yen for ticket, yen in tickets.items()}
                for kind, tickets in result["payouts"].items()
            },
        )
        rows = _pick_rows(day, race, picks, "live")
        totals.append(_race_totals(rows))
        pick_rows.extend(rows)
    metric = {
        "day": day,
        "provisional": True,
        "live_races": len(totals),
        "live": summarize(totals),
        "live_by_kind": _tally_by_kind(pick_rows),
    }
    return metric, pick_rows, pending


def fit_full(train):
    """展示タイム・風・波を含めたフルモデルを、train（対象日より前のレース）で学習する。"""
    return fit(train, 100, blind=False)


def _ml_metrics(model, day_races, first):
    win = model.win(day_races)
    orders = model.orders(day_races)
    return {
        "win_hit_rate": round(float(np.mean(win.argmax(axis=1) == first)), 6),
        "win_log_loss": round(float(log_loss(win, first)), 6),
        "win_brier": round(float(brier_score(win, first)), 6),
        "order_log_loss": round(float(_order_log_loss(orders, day_races)), 6),
        "calibration": calibration_bins(win, first),
    }


def evaluate_day(day, model, day_races, lane_prior, odds_map=None, predictions=None, full_model=None):
    """1日分の ML 精度・オッズ EV 検証・保存済みライブ予測の精度と精算結果を計算する。"""
    odds_map = odds_map or {}
    predictions = predictions or {}
    first = np.array([r.order[0] - 1 for r in day_races])
    blind_metrics = _ml_metrics(model, day_races, first)
    clipped_prior = np.clip(lane_prior, 1e-12, 1.0)

    ev_rows, ev_picks, odds_races = [], [], 0
    for race in day_races:
        key = (race.day, race.venue, race.no)
        if key not in odds_map:
            continue
        odds_races += 1
        rows = _pick_rows(day, race, race_picks(model, race, odds_map[key]), "ev")
        ev_rows.append(_race_totals(rows))
        ev_picks.extend(rows)
    ev_summary = summarize(ev_rows)

    live_probs, live_hits, live_rows, live_picks = [], [], [], []
    for race in day_races:
        key = (race.day, race.venue, race.no)
        pred = predictions.get(key)
        if not pred:
            continue
        probs = pred.get("win_probs")
        if probs and len(probs) == 6:
            live_probs.append(probs)
            live_hits.append(race.order[0] - 1)
        rows = _pick_rows(day, race, pred.get("picks", []), "live")
        live_rows.append(_race_totals(rows))
        live_picks.extend(rows)

    live_summary = summarize(live_rows)
    if live_probs:
        lp = np.clip(np.array(live_probs, dtype=float), 1e-12, 1.0)
        lp /= lp.sum(axis=1, keepdims=True)
        lh = np.array(live_hits, dtype=int)
        live_win_ll = float(log_loss(lp, lh))
        live_win_hit = float(np.mean(lp.argmax(axis=1) == lh))
        live_brier = brier_score(lp, lh)
    else:
        live_win_ll = live_win_hit = live_brier = None

    metric = {
        "day": day,
        "rule": RULE,
        "races": len(day_races),
        "win_hit_rate": blind_metrics["win_hit_rate"],
        "lane1_hit_rate": round(float(np.mean(first == 0)), 6),
        "win_log_loss": blind_metrics["win_log_loss"],
        "baseline_log_loss": round(float(-np.log(clipped_prior[first]).mean()), 6),
        "win_brier": blind_metrics["win_brier"],
        "order_log_loss": blind_metrics["order_log_loss"],
        "calibration": blind_metrics["calibration"],
        "odds_races": odds_races,
        "ev": ev_summary,
        "ev_by_kind": _tally_by_kind(ev_picks),
        "live_races": len(live_rows),
        "live_win_log_loss": round(live_win_ll, 6) if live_win_ll is not None else None,
        "live_win_hit_rate": round(live_win_hit, 6) if live_win_hit is not None else None,
        "live_brier": round(live_brier, 6) if live_brier is not None else None,
        "live": live_summary,
        "live_by_kind": _tally_by_kind(live_picks),
    }
    if full_model is not None:
        metric["full"] = _ml_metrics(full_model, day_races, first)
    return metric, ev_picks + live_picks


def _target_days(
    all_days,
    by_day,
    existing,
    lookback_days,
    min_train_days,
    odds_map,
    predictions,
    force,
    require_full=False,
):
    if len(all_days) <= min_train_days:
        return []
    eligible = all_days[min_train_days:]
    if force:
        return eligible
    recent = set(eligible[-lookback_days:]) if lookback_days > 0 else set()

    targets = []
    for day in eligible:
        keys = [(r.day, r.venue, r.no) for r in by_day[day]]
        odds_count = sum(1 for k in keys if k in odds_map)
        pred_count = sum(1 for k in keys if predictions.get(k))
        prev = existing.get(day)
        if prev is None:
            if day in recent or odds_count > 0 or pred_count > 0:
                targets.append(day)
            continue
        # オッズ記録やライブ予測が後から増えた日、通知ルールが変わった日、フルモデル未評価の日は再計算する
        if (
            prev.get("odds_races", 0) != odds_count
            or prev.get("live_races", 0) != pred_count
            or (prev.get("odds_races", 0) > 0 and prev.get("rule") != RULE)
            or (require_full and not prev.get("full"))
        ):
            targets.append(day)
    return targets


def update_daily_metrics(
    data_dir=Path("data"),
    lookback_days=14,
    min_train_days=30,
    force=False,
    fit_model=fit_notifier,
    fit_full_model=fit_full,
    now=None,
    races=None,
    fetch_result=None,
):
    """未評価・直近・オッズ/予測更新あり・通知ルール変更の日を評価し、data/metrics/ に保存する。"""
    data_dir = Path(data_dir)
    metrics_dir = data_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    daily_path = metrics_dir / "daily.jsonl"
    picks_path = metrics_dir / "picks.jsonl"
    status_path = metrics_dir / "status.json"

    races = load(data_dir) if races is None else races
    by_day = {}
    for race in races:
        by_day.setdefault(race.day, []).append(race)
    all_days = sorted(by_day)

    odds_map = load_odds(data_dir / "odds")
    predictions = load_predictions(data_dir / "predictions")
    existing_metrics = {row["day"]: row for row in load_jsonl(daily_path) if "day" in row}
    existing_picks = load_jsonl(picks_path)

    if len(all_days) <= min_train_days:
        print(f"skip evaluation: need >{min_train_days} result days (have {len(all_days)})", flush=True)
    targets = _target_days(
        all_days,
        by_day,
        existing_metrics,
        lookback_days,
        min_train_days,
        odds_map,
        predictions,
        force,
        require_full=fit_full_model is not None,
    )
    updated_picks_by_day = {}
    stamp = (now or datetime.now(JST)).isoformat(timespec="seconds")

    for day in targets:
        train = [r for d in all_days if d < day for r in by_day[d]]
        train_days = [d for d in all_days if d < day]
        first = np.array([r.order[0] - 1 for r in train])
        lane_prior = np.bincount(first, minlength=6) / len(first)
        model = fit_model(train)
        full_model = fit_full_model(train) if fit_full_model is not None else None
        metric, pick_rows = evaluate_day(
            day, model, by_day[day], lane_prior, odds_map, predictions, full_model=full_model
        )
        metric.update(
            {
                "model_kind": "blind",
                "train_days": len(train_days),
                "train_races": len(train),
                "train_start_day": train_days[0],
                "train_end_day": train_days[-1],
                "updated_at": stamp,
            }
        )
        existing_metrics[day] = metric
        updated_picks_by_day[day] = pick_rows
        full_part = f" full_ll={metric['full']['win_log_loss']:.4f}" if "full" in metric else ""
        print(
            f"evaluated {day}: {metric['races']}R log_loss={metric['win_log_loss']:.4f} "
            f"(base {metric['baseline_log_loss']:.4f}){full_part} hit={metric['win_hit_rate']:.1%} "
            f"odds={metric['odds_races']}R live={metric['live_races']}R",
            flush=True,
        )

    ordered_metrics = [existing_metrics[d] for d in sorted(existing_metrics)]
    kept_picks = [row for row in existing_picks if row.get("day") not in updated_picks_by_day]
    for day in sorted(updated_picks_by_day):
        kept_picks.extend(updated_picks_by_day[day])
    kept_picks.sort(key=lambda r: (r["day"], r["source"], r["venue"], r["no"], r["kind"], r["ticket"]))

    _write_jsonl(daily_path, ordered_metrics)
    _write_jsonl(picks_path, kept_picks)

    status = {
        "last_sync_at": stamp,
        "total_result_days": len(all_days),
        "latest_result_day": all_days[-1] if all_days else None,
        "evaluated_days": len(ordered_metrics),
        "updated_days": targets,
        "odds_days": len({d for d, _, _ in odds_map}),
        "odds_races": len(odds_map),
        "prediction_days": len({d for d, _, _ in predictions}),
        "prediction_races": len(predictions),
        "fetch": fetch_result,
    }
    _atomic_write_text(status_path, json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    return status


def format_cumulative(daily_rows, picks_rows):
    """記録を始めた日からの累計を Discord 向けテキストにする。精算済みの買い目が1点もなければ None。"""
    if not picks_rows:
        return None
    days = sorted(r["day"] for r in daily_rows if r.get("odds_races", 0) > 0 or r.get("live_races", 0) > 0)
    lines = [f"[zeebra] 累計 {format_day(days[0])}〜{format_day(days[-1])}（{len(days)}日）"]
    for source, label, back_label in (
        ("ev", "今の賭け方を全日に当てはめた場合", "払戻"),
        ("live", "運用で出した買い目を全部買った場合", "当選額"),
    ):
        rows = [r for r in picks_rows if r["source"] == source]
        if not rows:
            lines.append(f"{label}: 買い目なし")
            continue
        bets, hits, cost, back = _race_totals(rows)
        expected = sum(r["yen"] * r["ev"] for r in rows) / cost
        lines.append(
            f"{label}: {bets}点 的中{hits} / 賭け金 {cost:,}円 / {back_label} {back:,}円 / "
            f"回収率 {back / cost:.1%} / 通知時の見込み {expected:.1%}"
        )
    return "\n".join(lines)


def format_day(day):
    """YYMMDD または YYYYMMDD を YYYY-MM-DD に整形する。"""
    if len(day) == 6:
        return date(2000 + int(day[:2]), int(day[2:4]), int(day[4:6])).isoformat()
    if len(day) == 8:
        return f"{day[:4]}-{day[4:6]}-{day[6:8]}"
    return day
