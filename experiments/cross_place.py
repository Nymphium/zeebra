"""2連複と複勝を、2連単のオッズから逆算した確率で選んで買うと儲かるかを調べる。

python -m experiments.cross_place data --since 20261201 --until 20261231 --split 20261216

--split より前の日が評価する期間、--split 以降で締切前のオッズがない日が選ぶ期間、ある日が締切前の期間。
"""

import argparse
from bisect import bisect_right
from pathlib import Path

import numpy as np

from experiments.final_odds import read_points
from experiments.final_rules import (
    CURRENT_RULE,
    MIN_EVS,
    MIN_PROBS,
    _choose,
    choose_rule,
    final_rows,
    market_probs,
    roi,
    settle,
    table,
)
from experiments.second_place import diff
from zeebra.ev import summarize
from zeebra.races import load
from zeebra.tickets import TICKETS

KINDS = ("2連複", "複勝")
GRID = {"2連複": MIN_PROBS, "複勝": (0.0, 0.2, 0.4, 0.6, 0.8)}  # 確率の下限
EDGES = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
BIN_LABELS = ("<0.1", "0.1–0.2", "0.2–0.3", "0.3–0.5", "0.5–0.7", "0.7–0.9", "0.9+")
LEAD_POINTS = ("15分前", "5分前", "2分前")


def place_probs(odds):
    """2連単の取り分から 2連複の組と複勝の艇の確率を求める。2連単の30組がそろわなければ None。"""
    s = market_probs(odds, "2連単")
    if s is None:
        return None
    sets = [set(t) for t in TICKETS["2連単"]]
    pairs = np.array([s[[x == set(p) for x in sets]].sum() for p in TICKETS["2連複"]])
    boats = np.array([s[[b in x for x in sets]].sum() for (b,) in TICKETS["複勝"]])
    return {"2連複": pairs, "複勝": boats}


def kind_odds(odds, kind):
    """TICKETS[kind] の順のオッズ。票なしは 0。複勝は下限。"""
    by_kind = odds.get(kind, {})
    values = [by_kind.get("-".join(map(str, t))) for t in TICKETS[kind]]
    if kind == "複勝":
        values = [v[0] if v else 0 for v in values]
    return np.array([float(v or 0) for v in values])


def prepare(odds):
    """券種 → (2連単から逆算した確率, その券種のオッズ)。確率が作れなければ None。"""
    probs = place_probs(odds)
    return None if probs is None else {k: (probs[k], kind_odds(odds, k)) for k in KINDS}


def split_periods(days, split, lead_days):
    """(評価する期間, 選ぶ期間, 締切前の期間)。"""
    days = sorted(days)
    later = [d for d in days if d >= split]
    return (
        [d for d in days if d < split],
        [d for d in later if d not in lead_days],
        [d for d in later if d in lead_days],
    )


def stats(items, kind, rule):
    """items は (レース, その時点の prepare, 確定の prepare)。その時点の確率とオッズで選び、払戻で精算する。"""
    rows, by_day, picks, ratios, ev_final = [], {}, set(), [], []
    expected = 0.0
    for race, at, final in items:
        probs, odds = at[kind]
        row = settle(race, kind, probs, odds, *rule)
        rows.append(row)
        by_day.setdefault(race.day, []).append(row)
        for n in _choose(probs, odds, *rule):
            picks.add((race.day, race.venue, race.no, int(n)))
            ratios.append(final[kind][1][n] / odds[n])
            ev_final.append(final[kind][0][n] * final[kind][1][n])
            if not race.void.intersection(TICKETS[kind][n]):
                expected += probs[n]
    out = summarize(rows) | {"races": len(rows), "picks": picks}
    out["ratio"] = float(np.median(ratios)) if ratios else float("nan")
    out["ev_final"] = float(np.mean(ev_final)) if ev_final else float("nan")
    out["calibration"] = out["hits"] / expected if expected else float("nan")
    out["days"] = len(by_day)
    out["days_over"] = sum(summarize(r)["roi"] > 1 for r in by_day.values())
    return out


EVAL_HEADER = ["券種", "下限", "しきい値", "選ぶ期間 点数", "選ぶ期間 的中数", "選ぶ期間 回収率"]
EVAL_HEADER += ["評価 レース数", "評価 点数", "評価 的中数", "評価 購入額", "評価 払戻額", "評価 回収率"]
EVAL_HEADER += ["的中数÷確率の合計", "100%超の日数÷日数"]


def _eval_row(kind, rule, a, b):
    return [kind, *rule, a["bets"], a["hits"], roi(a), b["races"], b["bets"], b["hits"], b["cost"], b["back"]] + [
        roi(b),
        f"{b['calibration']:.3f}",
        f"{b['days_over']}/{b['days']}",
    ]


def accuracy(items):
    """表1。items は (レース, 確定の行のオッズ, 確定の prepare)。返還艇のあるレースは除く。"""
    ok = [(r, o, p) for r, o, p in items if not r.void]
    implied, market = [], []
    for race, odds, probs in ok:
        q = market_probs(odds, "2連複")
        if q is None:
            continue
        hit = TICKETS["2連複"].index(tuple(sorted(race.order[:2])))
        implied.append(-np.log(probs["2連複"][0][hit]))
        market.append(-np.log(q[hit]))
    implied, market = np.array(implied), np.array(market)
    d = implied - market
    upper = d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d))

    print("## 表1: 確率の正確さ（評価する期間）\n")
    print(f"- 返還艇があって表1から除いたレース数: {len(items) - len(ok)}")
    print(f"- 2連複の市場の全組がそろわず除いたレース数: {len(ok) - len(d)}\n")
    header = ["レース数", "2連複の市場", "2連単から逆算", "逆算 − 市場（±95%）"]
    print(table(header, [[len(d), f"{market.mean():.4f}", f"{implied.mean():.4f}", diff(implied, market)]]))

    bins = [[0, 0.0, 0] for _ in BIN_LABELS]
    for race, _, probs in ok:
        for (boat,), p in zip(TICKETS["複勝"], probs["複勝"][0]):
            cell = bins[bisect_right(EDGES, p)]
            cell[0] += 1
            cell[1] += p
            cell[2] += boat in race.order[:2]
    rows = [[label, n, f"{s:.1f}", h, f"{h / s:.3f}" if s else "-"] for label, (n, s, h) in zip(BIN_LABELS, bins)]
    print(table(["複勝の確率の区間", "艇数", "確率の合計", "入った数", "入った数÷確率の合計"], rows))
    accurate = "2連単から逆算した確率のほうが正確" if upper < 0 else "2連単から逆算した確率のほうが正確とはいえない"
    print(f"(a) 2連複: {accurate}\n")


def main(data, since, until, split):
    since, until, split = since[2:], until[2:], split[2:]
    races = {(r.day, r.venue, r.no): r for r in load(data) if since <= r.day <= until}
    odds_dir = Path(data) / "odds"
    days = sorted(p.stem[2:] for p in (odds_dir / "final").glob("*.jsonl") if since <= p.stem[2:] <= until)
    lead_days = {d for d in days if (odds_dir / "lead2" / f"20{d}.jsonl").exists()}
    periods = split_periods(days, split, lead_days)
    names = ("評価する期間", "選ぶ期間", "締切前の期間")
    finals = final_rows(data, days)

    print(f"# 2連単の市場の確率で 2連複・複勝を選んだ場合 (20{since}〜20{until})\n")
    items, counts = [], []
    for name, period in zip(names, periods):
        keys = sorted(k for k in finals if k[0] in period)
        used, no_result, incomplete, short = [], 0, 0, 0
        for key in keys:
            race = races.get(key)
            if race is None:
                no_result += 1
                continue
            final = prepare(finals[key]["odds"])
            if final is None:
                incomplete += 1
                continue
            used.append((race, finals[key]["odds"], final))
            short += len(race.payouts.get("複勝", {})) < 2
        items.append(used)
        no_row = sum(1 for k in races if k[0] in period and k not in finals)
        counts.append([name, len(period), len(used), no_row, no_result, incomplete, short])
        print(f"- {name}の日: {', '.join('20' + d for d in period)}")
    header = ["期間", "日数", "使ったレース", "確定の行がなく除いた", "成績がなく除いた", "2連単がそろわず除いた"]
    print("\n" + table([*header, "複勝の払戻が2艇ぶんない（除かない）"], counts))

    accuracy(items[0])

    evaluate, select = ([(r, p, p) for r, _, p in items[i]] for i in (0, 1))
    chosen, rows, grid_rows, verdicts = {}, [], [], []
    for kind in KINDS:
        grid = {(mp, ev): stats(select, kind, (mp, ev)) for mp in GRID[kind] for ev in MIN_EVS}
        grid_rows += [[kind, *rule, a["bets"], a["hits"], roi(a)] for rule, a in grid.items()]
        rule = chosen[kind] = choose_rule(grid)
        if rule is None:
            rows.append([kind, "該当なし"] + ["-"] * (len(EVAL_HEADER) - 2))
            verdicts.append(f"{kind}: 該当なし")
            continue
        b = stats(evaluate, kind, rule)
        rows.append(_eval_row(kind, rule, grid[rule], b))
        if b["roi"] - b["margin"] > 1:
            verdict = "確定オッズが分かれば儲かる"
        elif b["roi"] > 1:
            verdict = "向きは同じだが確かではない"
        else:
            verdict = "儲からない"
        verdicts.append(f"{kind}: {verdict}")
    print("## 表2: 確定オッズで選ぶ\n")
    print(table(EVAL_HEADER, rows))
    current = _eval_row(
        "2連複（今の通知のしきい値）",
        CURRENT_RULE,
        stats(select, "2連複", CURRENT_RULE),
        stats(evaluate, "2連複", CURRENT_RULE),
    )
    print(table(EVAL_HEADER, [current]))
    print("".join(f"(b) {v}\n" for v in verdicts))

    lead = periods[2]
    _, _, points = read_points(data, f"20{lead[0]}", f"20{lead[-1]}")
    finals_items = {(r.day, r.venue, r.no): (r, p) for r, _, p in items[2]}
    lead_items, counts = {}, []
    for name in LEAD_POINTS:
        found = [(k, row) for k, row in sorted(points[name].items()) if k in finals_items]
        used = [(finals_items[k], prepare(row["odds"])) for k, row in found]
        lead_items[name] = [(r, at, final) for (r, final), at in used if at is not None]
        counts.append([name, len(found), len(lead_items[name]), len(found) - len(lead_items[name])])
    lead_items["確定"] = [(r, p, p) for r, p in finals_items.values()]
    counts.append(["確定", len(finals_items), len(finals_items), 0])

    print("## 表3: 締切前のオッズで選ぶ\n")
    print(table(["時点", "行があったレース", "使ったレース", "2連単がそろわず除いたレース"], counts))
    header = ["券種", "時点", "レース数", "点数", "的中数", "回収率", "確定÷時点の中央値", "確定で見た期待値 平均"]
    rows, verdicts = [], []
    for kind in KINDS:
        rule = chosen[kind]
        if rule is None:
            continue
        baseline = stats(lead_items["確定"], kind, rule)["picks"]
        candidate = False
        for name, group in lead_items.items():
            r = stats(group, kind, rule)
            cells = [kind, name, r["races"], r["bets"], r["hits"], roi(r), f"{r['ratio']:.3f}", f"{r['ev_final']:.3f}"]
            rows.append([*cells, len(r["picks"] & baseline)])
            candidate |= name in ("5分前", "2分前") and r["ev_final"] > 1 and r["roi"] > 1
        verdicts.append(f"{kind}: {'候補' if candidate else '締切前に選ぶと期待値が 1 を下回る'}")
    print(table([*header, "確定で選んだ買い目との重なり"], rows))
    print("".join(f"(c) {v}\n" for v in verdicts))

    print("## 格子の全体（選ぶ期間）\n")
    print(table(["券種", "下限", "しきい値", "点数", "的中数", "回収率"], grid_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--since", required=True, help="YYYYMMDD")
    parser.add_argument("--until", required=True, help="YYYYMMDD")
    parser.add_argument("--split", required=True, help="YYYYMMDD。これより前の日を評価する期間にする")
    args = parser.parse_args()
    main(args.data, args.since, args.until, args.split)
