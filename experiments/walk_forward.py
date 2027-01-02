"""締切5分前に選ぶ買い方を、毎日「前日までで調整して、その日の買い目を精算する」形で積み上げて評価する。

python -m experiments.walk_forward data --history-since 20261106 --until 20270101

--history-since は確定オッズがそろっている最初の日。当たりと外れがどちらも MIN_EACH 回以上で、回収率の95%幅が WIDTH 以内になった最初の日に判定を固定する。
"""

import argparse
from pathlib import Path

import numpy as np

from experiments.final_odds import (
    GS,
    MIN_Q,
    _clip,
    _odds,
    blend_votes,
    collect,
    estimate_votes,
    fit,
    implied_win,
    shares,
)
from experiments.final_rules import MIN_BETS, final_rows, lead_rows, roi, table
from zeebra.daily import load_jsonl
from zeebra.ev import evaluate, load_odds, settle_picks, summarize
from zeebra.notify import fit_notifier, race_picks
from zeebra.races import load
from zeebra.tickets import _WINS, TICKETS

WIDTH = 0.10  # 回収率の95%幅がこれ以内になったら判定する
MIN_EACH = 10  # 当たりと外れがこの回数に満たないうちは、幅が狭く見えるので判定しない
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)  # 1号艇の q のしきい値の候補
NOTIFY = "今の通知ルール"
LANE1 = {"1号艇の単勝": "単勝", "1号艇の複勝": "複勝"}
EV_WAY = "見積もった期待値1以上の単勝"
WAYS = (NOTIFY, *LANE1, EV_WAY)


def _pick(kind, ticket):
    return {"kind": kind, "ticket": ticket, "yen": 100}


def choose_threshold(history, kind, day):
    """history は (day, 場, レース) → (確定の q, レース)。day より前で、回収率が最大のしきい値を選ぶ。"""
    past = [(q, race) for key, (q, race) in history.items() if key[0] < day]
    rois = {}
    for threshold in THRESHOLDS:
        rows = [settle_picks(race, [_pick(kind, "1")]) for q, race in past if q >= threshold]
        if len(rows) >= MIN_BETS:
            rois[threshold] = summarize(rows)["roi"]
    return max(rois, key=rois.get, default=None)


def _votes(rows):
    return {key: estimate_votes(_odds(row, "単勝")) for key, row in rows.items()}


def choose_votes_weight(day, rows, finals, results):
    """day より前の締切前の記録で (G, 票数の中央値) を選ぶ。使える日がなければ None。"""
    past = {key: row for key, row in rows.items() if key[0] < day}
    usable = [k for k in past if (_odds(finals[k], "単勝") > 0).all() and shares(_odds(past[k], "単勝")) is not None]
    if not usable:
        return None
    data, _ = collect(past, finals, _votes(past), results)
    median = float(np.nanmedian(data["N"]))
    data["N"] = np.where(np.isnan(data["N"]), median, data["N"])
    best = fit(lambda d, c: blend_votes(d["s"], d["q"], d["N"], c[0]), [(g,) for g in GS], data)
    return best[0], median


def ev_picks(row, q, g, median):
    """5分前の行だけから、見積もった期待値が1以上の単勝を選ぶ。"""
    odds = _odds(row, "単勝")
    s = shares(odds)
    if s is None:
        return []
    votes = estimate_votes(odds)
    total = median if votes is None else votes[0]
    p = _clip(blend_votes(s[None], q[None], np.array([total], float), g))[0]
    return [_pick("単勝", str(b + 1)) for b in np.flatnonzero((q >= MIN_Q) & (q * 0.75 / p >= 1))]


def walk(days, rows, finals, results):
    """1号艇と期待値の買い方を日ごとに進める。

    rows は締切前の行、finals は確定の行(過去の日を含む)、results はレース。どれも (day, 場, レース) がキー。
    戻り値は {"day", "way", "value", "races": [(キー, 買い目, 精算結果か None)]}。
    買い目は当日の rows だけで決め、当日の finals と results は精算にしか使わない。
    """
    history = {}
    for key, row in finals.items():
        q = implied_win(row)
        if q is not None and key in results:
            history[key] = q[0], results[key]

    records = []
    for day in days:
        today = {k: implied_win(rows[k]) for k in sorted(rows) if k[0] == day and k in finals}
        today = {k: q for k, q in today.items() if q is not None}
        chosen = {way: choose_threshold(history, kind, day) for way, kind in LANE1.items()}
        chosen[EV_WAY] = choose_votes_weight(day, rows, finals, results)
        for way, value in chosen.items():
            races = []
            for key, q in today.items() if value is not None else ():
                if way == EV_WAY:
                    picks = ev_picks(rows[key], q, *value)
                else:
                    picks = [_pick(LANE1[way], "1")] if q[0] >= value else []
                settled = settle_picks(results[key], picks) if key in results else None
                if picks:
                    races.append((key, picks, settled))
            shown = value[0] if way == EV_WAY and value else value
            records.append({"day": day, "way": way, "value": shown, "races": races})
    return records


def notify_records(days, races, odds_map, finals):
    """今の通知ルール。精算は evaluate の結果をそのまま使い、買い目は同じモデルで出し直す。"""
    odds_map = {k: v for k, v in odds_map.items() if k[0] in days}
    models = []

    def fit_model(train):
        models.append(fit_notifier(train))
        return models[-1]

    by_day = evaluate(races, odds_map, fit_model)
    records = []
    for (day, rows), model in zip(by_day.items(), models, strict=True):
        target = [r for r in races if r.day == day and (r.day, r.venue, r.no) in odds_map]
        picked = []
        for race, settled in zip(target, rows, strict=True):
            key = (race.day, race.venue, race.no)
            picks = race_picks(model, race, odds_map[key])
            if picks:
                picked.append((key, picks, settled))
        records.append({"day": day, "way": NOTIFY, "value": None, "races": picked})
    return records


def final_value(row, pick):
    """確定の2連単から逆算した的中確率 × その券種の確定オッズ(複勝は下限)。確定オッズがなければ None。"""
    exacta = shares(_odds(row, "2連単"))
    odds = row["odds"].get(pick["kind"], {}).get(pick["ticket"])
    if isinstance(odds, list):
        odds = odds[0]
    if exacta is None or not odds:
        return None
    ticket = tuple(map(int, pick["ticket"].split("-")))
    return float(odds) * sum(p for order, p in zip(TICKETS["2連単"], exacta) if _WINS[pick["kind"]](ticket, order))


def judge(summary, refunds):
    """refunds は返還になった買い目の数。当たりにも外れにも数えない。"""
    # round は浮動小数の誤差で境界がずれないようにするため
    margin = round(summary["margin"], 9)
    reasons = []
    if min(summary["hits"], summary["bets"] - summary["hits"] - refunds) < MIN_EACH:
        reasons.append("当たり・外れの回数が足りない")
    if margin > WIDTH:
        reasons.append("幅が基準より広い")
    if reasons:
        return f"まだ（{'、'.join(reasons)}）"
    if round(summary["roi"] - margin, 9) > 1:
        return "儲かる"
    if round(summary["roi"] + margin, 9) < 1:
        return "儲からない"
    return "100%と区別できない"


def main(data, history_since, until):
    odds_dir = Path(data) / "odds"
    history_since, until = history_since[2:], until[2:]
    races = load(data)
    results = {(r.day, r.venue, r.no): r for r in races if history_since <= r.day <= until}
    have = {p.stem[2:] for p in odds_dir.glob("*.jsonl")} & {p.stem[2:] for p in (odds_dir / "final").glob("*.jsonl")}
    days = sorted(have & {key[0] for key in results})
    history_days = sorted(p.stem[2:] for p in (odds_dir / "final").glob("*.jsonl"))
    finals = final_rows(data, [d for d in history_days if history_since <= d <= until])
    rows = lead_rows([row for d in days for row in load_jsonl(odds_dir / f"20{d}.jsonl")], finals, 5)

    records = notify_records(days, races, load_odds(odds_dir), finals) + walk(days, rows, finals, results)

    print(f"# 締切5分前に選ぶ買い方の積み上げ (〜20{until})\n")
    print(f"- 評価した日: {', '.join('20' + d for d in days)}")
    print(f"- 過去の確定オッズ: 20{min(k[0] for k in finals)} から")
    print(
        f"- 判定の基準: 当たりと外れが各{MIN_EACH}回以上で、回収率の95%幅が {WIDTH:.0%} 以内になった最初の日に固定する\n"
    )

    totals, daily = [], []
    for way in WAYS:
        seen, evs, missing, hit_days, refunds, fixed, days_used = [], [], 0, 0, 0, None, 0
        for record in (r for r in records if r["way"] == way):
            day, value = record["day"], record["value"]
            settled = [s for _, _, s in record["races"] if s is not None]
            for key, picks, result in record["races"]:
                if result is None:
                    continue
                for pick in picks:
                    refunds += bool(results[key].void.intersection(map(int, pick["ticket"].split("-"))))
                    ev = final_value(finals[key], pick) if key in finals else None
                    if ev is None:
                        missing += 1
                    else:
                        evs.append(ev)
            days_used += way == NOTIFY or value is not None
            hit_days += bool(settled)
            seen += settled
            verdict = judge(summarize(seen), refunds)
            if fixed is None and not verdict.startswith("まだ"):
                fixed = f"{verdict}（20{day}に確定）"
            r = summarize(settled)
            shown = "-" if value is None else value
            daily.append(["20" + day, way, shown, r["bets"], r["hits"], r["cost"], r["back"]])
        r = summarize(seen)
        totals.append(
            [way, days_used, len(seen), r["bets"], r["hits"], r["bets"] - r["hits"] - refunds, refunds]
            + [r["cost"], r["back"]]
            + [roi(r) if r["bets"] else "-", f"{np.mean(evs):.3f}" if evs else "-", missing, fixed or judge(r, refunds)]
        )
    print("## 表1: 買い方ごとの累計\n")
    header = [
        "買い方",
        "日数",
        "買い目のあったレース数",
        "点数",
        "的中数",
        "外れ",
        "返還",
        "購入額",
        "払戻額",
        "回収率",
    ]
    print(table([*header, "確定で見た期待値の平均", "確定オッズがなく除いた点数", "判定"], totals))
    print("## 表2: 日ごと\n")
    daily.sort(key=lambda row: (row[0], WAYS.index(row[1])))
    print(table(["日", "買い方", "選ばれた値（しきい値、G）", "点数", "的中数", "購入額", "払戻額"], daily))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--history-since", required=True, help="YYYYMMDD。確定オッズがそろっている最初の日")
    parser.add_argument("--until", required=True, help="YYYYMMDD")
    args = parser.parse_args()
    main(args.data, args.history_since, args.until)
