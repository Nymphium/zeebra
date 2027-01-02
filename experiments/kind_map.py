"""締切前のオッズに頼らずに買える「券種 × 確率の区間」の組があるかを調べ、今の通知ルールと比べる。

python -m experiments.kind_map data --since 20261201 --until 20270101 --split 20261216

確率は2連単のオッズから逆算する。--split より前の日を評価する期間、
以降で2分前のオッズがない日を選ぶ期間、ある日を締切前の期間にする。
"""

import argparse
from pathlib import Path

import numpy as np

from experiments.cross_place import kind_odds, prepare, split_periods
from experiments.ev_map import RESULT, _mean, _result_cells, _verdict
from experiments.final_odds import read_points
from experiments.final_rules import exacta_win, final_rows, market_probs, roi, settle, table
from zeebra.ev import load_odds, settle_picks, summarize
from zeebra.notify import NOTIFY_KINDS, fit_notifier, race_picks
from zeebra.races import load
from zeebra.tickets import TICKETS

# 券種 → 確率の区間の境。境ちょうどは上の区間
EDGES = {
    "単勝": (0.3, 0.5, 0.6, 0.7, 0.8, 0.9),
    "複勝": (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
    "2連複": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    "2連単": (0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
}
BETS_MIN = 200  # 最良の組にする区間の、選ぶ期間の買い目の下限


def kind_data(odds):
    """券種 → (2連単から逆算した確率, その券種のオッズ)。2連単の30組がそろわなければ None。"""
    place = prepare(odds)
    if place is None:
        return None
    return place | {
        "単勝": (exacta_win(odds), kind_odds(odds, "単勝")),
        "2連単": (market_probs(odds, "2連単"), kind_odds(odds, "2連単")),
    }


def band_ids(kind, probs):
    return np.searchsorted(EDGES[kind], probs, side="right")


def band_name(kind, band):
    edges = EDGES[kind]
    if band == 0:
        return f"<{edges[0]}"
    return f"{edges[-1]}+" if band == len(edges) else f"{edges[band - 1]}–{edges[band]}"


def best_band(results):
    """区間 → summarize の結果 から (買い目が足りて回収率が最大の区間, 買う組か) を返す。"""
    enough = [b for b, r in results.items() if r["bets"] >= BETS_MIN]
    best = max(enough, key=lambda b: results[b]["roi"], default=None)
    return best, best is not None and results[best]["roi"] >= 1


def buy(race, kind, mask):
    """mask の買い目を100円ずつ買って精算する。"""
    return settle(race, kind, mask.astype(float), np.ones(len(mask)), 0.5, 0)


def final_ev(data, pick):
    """買い目の (確定で見た期待値, 確定オッズ)。確定の確率か確定オッズがなければ None。"""
    if data is None:
        return None
    probs, odds = data[pick["kind"]]
    n = TICKETS[pick["kind"]].index(tuple(map(int, pick["ticket"].split("-"))))
    return (float(probs[n] * odds[n]), float(odds[n])) if odds[n] > 0 else None


def _void(race, kind):
    return np.array([bool(race.void.intersection(t)) for t in TICKETS[kind]])


def map_cells(items, kind, band):
    """表1の1行。items は (レース, 確定の kind_data)。"""
    rows, probs, live, odds = [], [], 0.0, []
    for race, data in items:
        p, o = data[kind]
        mask = (band_ids(kind, p) == band) & (o > 0)
        row = buy(race, kind, mask)
        rows.append(row)
        probs.extend(p[mask])
        odds.extend(o[mask])
        live += p[mask & ~_void(race, kind)].sum()
    r = summarize(rows)
    if not r["bets"]:
        return r, [0] + ["-"] * 10
    odds = np.array(odds)
    ev = "-" if kind == "2連単" else f"{_mean(np.array(probs) * odds):.3f}"
    cells = [r["bets"], f"{sum(probs):.1f}", r["hits"], f"{r['hits'] / live:.3f}" if live else "-"]
    cells += [f"{np.median(odds):.1f}", f"{np.mean(odds == 1.0):.1%}", ev, r["cost"], r["back"], roi(r)]
    return r, cells


def lead_cells(items, kind, band):
    """表3の1行。items は (レース, その時点の kind_data, 確定の kind_data)。その時点の確率で区間を決める。"""
    rows, ev, same = [], [], []
    for race, at, final in items:
        p, o = at[kind]
        mask = (band_ids(kind, p) == band) & (o > 0)
        rows.append(buy(race, kind, mask))
        ev.extend(final[kind][0][mask] * final[kind][1][mask])
        same.extend(band_ids(kind, final[kind][0][mask]) == band)
    r = summarize(rows)
    return [
        len(items),
        r["bets"],
        r["hits"],
        roi(r),
        "-" if kind == "2連単" or not ev else f"{_mean(ev):.3f}",
        f"{np.mean(same):.1%}" if same else "-",
    ]


def notify_picks(data, races, days):
    """days の (レース, 買い目) の並び。zeebra.ev.evaluate と同じく、日ごとにその日より前のレースで学習する。"""
    odds_map = load_odds(Path(data) / "odds")
    out = []
    for day in days:
        train = [r for r in races if r.day < day]
        target = [r for r in races if r.day == day and (r.day, r.venue, r.no) in odds_map]
        if train and target:
            model = fit_notifier(train)
            out += [(r, race_picks(model, r, odds_map[r.day, r.venue, r.no])) for r in target]
    return out


def notify_report(picks, finals):
    """表4を出し、確定で見た期待値の平均（全体）を返す。picks は notify_picks の結果。"""
    everything = summarize([settle_picks(r, p) for r, p in picks])
    print("## 表4: 今の通知ルールの買い目\n")
    print("確定の行の有無によらない全体（毎朝の集計との照合用）:\n")
    print(table(["レース数", *RESULT], [[len(picks), *_result_cells(everything)]]))

    rows, means, no_row, no_ev = [], None, 0, 0
    for kind in (*NOTIFY_KINDS, "全体"):
        settled, ratios, values = [], [], []
        for race, race_bets in picks:
            key = race.day, race.venue, race.no
            chosen = [p for p in race_bets if kind in (p["kind"], "全体")]
            if key not in finals:
                no_row += len(chosen) if kind == "全体" else 0
                continue
            settled.append(settle_picks(race, chosen))
            final = kind_data(finals[key]["odds"])
            for pick in chosen:
                found = final_ev(final, pick)
                if found is None:
                    no_ev += 1 if kind == "全体" else 0
                    continue
                values.append(found[0])
                ratios.append(found[1] / pick["odds"])
        r = summarize(settled)
        ratio = f"{np.median(ratios):.3f}" if ratios else "-"
        rows.append([kind, *_result_cells(r), ratio, f"{_mean(values):.3f}" if values else "-"])
        if kind == "全体":
            means = _mean(values)
    print("確定の行があるレース:\n")
    print(table(["券種", *RESULT, "確定÷5分前の中央値", "確定で見た期待値 平均"], rows))
    print(f"- 確定の行がない買い目: {no_row}")
    print(f"- 確定の確率か確定オッズがなくて期待値を出せない買い目: {no_ev}\n")
    return means


def main(data, since, until, split):
    since, until, split = since[2:], until[2:], split[2:]
    loaded = load(data)
    races = {(r.day, r.venue, r.no): r for r in loaded if since <= r.day <= until}
    odds_dir = Path(data) / "odds"
    days = sorted(p.stem[2:] for p in (odds_dir / "final").glob("*.jsonl") if since <= p.stem[2:] <= until)
    lead_days = {d for d in days if (odds_dir / "lead2" / f"20{d}.jsonl").exists()}
    evaluate_days, select_days, pre_days = split_periods(days, split, lead_days)
    finals = final_rows(data, days)

    print(f"# 券種 × 確率の区間の地図 (20{since}〜20{until})\n")
    periods, counts = {}, []
    names = ("評価する期間", "選ぶ期間", "締切前の期間")
    for name, period in zip(names, (evaluate_days, select_days, pre_days)):
        keys = sorted(k for k in finals if k[0] in period)
        used, no_result, incomplete = [], 0, 0
        for key in keys:
            race = races.get(key)
            if race is None:
                no_result += 1
                continue
            final = kind_data(finals[key]["odds"])
            if final is None:
                incomplete += 1
                continue
            used.append((race, final))
        periods[name] = used
        no_row = sum(1 for k in races if k[0] in period and k not in finals)
        counts.append([name, len(period), len(used), no_row, no_result, incomplete])
        print(f"- {name}の日: {', '.join('20' + d for d in period)}")
    header = ["期間", "日数", "使ったレース", "確定の行がなく除いた", "成績がなく除いた", "2連単がそろわず除いた"]
    print("\n" + table(header, counts))
    rows = [[k, *(sum(int((d[k][1] <= 0).sum()) for _, d in periods[n]) for n in names)] for k in EDGES]
    print("オッズが0で買わない買い目の数:\n")
    print(table(["券種", *names], rows))

    # 表1
    rows, results = [], {}
    for kind, edges in EDGES.items():
        results[kind] = {}
        for band in range(len(edges) + 1):
            for name in ("選ぶ期間", "評価する期間"):
                r, cells = map_cells(periods[name], kind, band)
                rows.append([kind, band_name(kind, band), name, *cells])
                if name == "選ぶ期間":
                    results[kind][band] = r
    header = ["券種", "確率の区間", "期間", "買い目", "確率の合計", "的中数", "的中数÷確率の合計"]
    header += ["確定オッズ中央値", "1.0倍の割合", "確率×オッズ 平均", "購入額", "払戻額", "回収率"]
    print("## 表1: 組ごとの地図\n")
    print(table(header, rows))

    # 表2
    best, rows, verdicts, eval_roi = {}, [], [], {}
    for kind in EDGES:
        band, buying = best_band(results[kind])
        if band is None:
            rows.append([kind, "該当なし"] + ["-"] * 7)
            continue
        best[kind] = band
        for name in ("選ぶ期間", "評価する期間"):
            items = periods[name]
            r, _ = map_cells(items, kind, band)
            over = "-"
            if name == "評価する期間":
                eval_roi[kind] = r["roi"]
                daily = [map_cells([i for i in items if i[0].day == d], kind, band)[0] for d in sorted(evaluate_days)]
                daily = [x for x in daily if x["bets"]]
                over = f"{sum(x['roi'] > 1 for x in daily)}/{len(daily)}"
                if buying:
                    yes = "締切前のオッズに頼らずに買える組がある"
                    verdicts.append(f"{kind}: {_verdict(r, yes, '候補（日数を増やして再評価）', 'ない')}")
            rows.append([kind, band_name(kind, band), name, *_result_cells(r), over, "はい" if buying else "いいえ"])
    print("## 表2: 最良の組の評価\n")
    print(table(["券種", "確率の区間", "期間", *RESULT, "100%超の日数÷日数", "買う組"], rows))
    print("".join(f"判定 (a) {v}\n" for v in verdicts) or "判定 (a): ない（買う組がない）\n")

    # 表3
    finals_items = {(r.day, r.venue, r.no): (r, d) for r, d in periods["締切前の期間"]}
    _, _, points = read_points(data, f"20{pre_days[0]}", f"20{pre_days[-1]}")
    lead = {}
    for name in ("5分前", "2分前"):
        found = [(r, kind_data(points[name][k]["odds"]), d) for k, (r, d) in finals_items.items() if k in points[name]]
        lead[name] = [i for i in found if i[1] is not None]
    lead["確定"] = [(r, d, d) for r, d in finals_items.values()]
    rows = [
        [kind, band_name(kind, band), name, *lead_cells(items, kind, band)]
        for kind, band in best.items()
        for name, items in lead.items()
    ]
    header = ["券種", "確率の区間", "時点", "レース数", "買い目", "的中数", "回収率"]
    print("## 表3: 締切前の確率で組を決める\n")
    print(table([*header, "確定の確率×確定オッズ 平均", "確定でも同じ区間の割合"], rows))

    ev = notify_report(notify_picks(data, loaded, pre_days), finals)
    rows = []
    for kind, value in eval_roi.items():
        verdict = "組で買うほうが損が小さい" if value - ev >= 0.05 else "そうとはいえない"
        rows.append([kind, f"{value:.3f}", f"{ev:.3f}", f"{value - ev:+.3f}", verdict])
    print("## 判定 (b): 最良の組（評価する期間の回収率）と今の通知ルール（確定で見た期待値）\n")
    print(table(["券種", "最良の組の回収率", "今のルールの期待値", "差", "今のルールより損が小さいか"], rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--since", required=True, help="YYYYMMDD")
    parser.add_argument("--until", required=True, help="YYYYMMDD")
    parser.add_argument("--split", required=True, help="この日より前が評価する期間。YYYYMMDD")
    args = parser.parse_args()
    main(args.data, args.since, args.until, args.split)
