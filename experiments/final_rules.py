"""締切の時点で確定オッズが分かるとした場合に儲かる買い方があるかを、前半で選んで後半で1回だけ評価する。

python -m experiments.final_rules data --since 20261216 --until 20261231 [--lead]

--lead は、単勝を締切前のオッズで選んで払戻で精算した表だけを出す。
"""

import argparse
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.second_place import Period, diff, pair_probs
from zeebra.daily import load_jsonl
from zeebra.ev import settle_picks, summarize
from zeebra.races import load
from zeebra.schedule import _page_time, is_final
from zeebra.tickets import TICKETS

KINDS = ("単勝", "2連単", "2連複")
MIN_PROBS = (0.0, 0.05, 0.1, 0.2, 0.3)  # 確率の下限
MIN_EVS = (1.0, 1.1, 1.2, 1.3, 1.5, 2.0)  # 確率 × 確定オッズ がこの値より大きい
WEIGHTS = tuple(i / 10 for i in range(11))  # 混ぜるときのモデルの重み
MIN_BETS = 100  # 前半でこの点数に満たないしきい値の組は選ばない
ODDS_BANDS = ((2, 5, 10, 20, 50, 100), ("<2", "2–5", "5–10", "10–20", "20–50", "50–100", "100+"))
CURRENT_RULE = (0.3, 1.5)  # 今の通知ルールの確率の下限としきい値
MODELS = ("今のモデル", "S3")
# 時点の名前, 締切の何分前, odds/ の下のディレクトリ
POINTS = (("60分前", 60, "lead60"), ("15分前", 15, "lead15"), ("5分前", 5, ""), ("2分前", 2, "lead2"))
TOLERANCE_MINUTES = 2.0
LEAD_RULES = {"今のモデル": (0.2, 1.3), "混合（今）": (0.1, 1.2)}  # 確定オッズの前半で選ばれた (下限, しきい値)


def _key(ticket):
    return "-".join(map(str, ticket))


def _odds_array(odds, kind):
    """TICKETS[kind] の順のオッズ。全組がそろわないか、0以下があれば None。"""
    by_kind = odds.get(kind, {})
    values = np.array([float(by_kind.get(_key(t)) or 0) for t in TICKETS[kind]])
    return values if (values > 0).all() else None


def market_probs(odds, kind):
    values = _odds_array(odds, kind)
    return None if values is None else (1 / values) / (1 / values).sum()


def mix(p, q, w):
    b = p**w * q ** (1 - w)
    return b / b.sum(-1, keepdims=True)


def _losses(probs, hit):
    return -np.log(probs[np.arange(len(hit)), hit])


def choose_weight(p, q, hit):
    return min(WEIGHTS, key=lambda w: _losses(mix(p, q, w), hit).mean())


def _choose(probs, odds, min_prob, min_ev):
    return np.flatnonzero((probs >= min_prob) & (probs * odds > min_ev))


def settle(race, kind, probs, odds, min_prob, min_ev):
    chosen = _choose(probs, odds, min_prob, min_ev)
    return settle_picks(race, [{"kind": kind, "ticket": _key(TICKETS[kind][n]), "yen": 100} for n in chosen])


def choose_rule(results):
    """(下限, しきい値) → summarize の結果 から、点数が足りて「回収率 − 幅」が最大のキーを返す。"""
    enough = [k for k, r in results.items() if r["bets"] >= MIN_BETS]
    return max(enough, key=lambda k: results[k]["roi"] - results[k]["margin"], default=None)


def split_days(days):
    days = sorted(days)
    half = (len(days) + 1) // 2
    return days[:half], days[half:]


def band(odds):
    return bisect_right(ODDS_BANDS[0], odds)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def roi(r):
    return f"{r['roi']:.2%} ±{r['margin']:.2%}"


def final_rows(data, days):
    """(day(YYMMDD), 場, レース) → 確定オッズの行。同じレースは後の行を採る。"""
    out = {}
    for day in days:
        for row in load_jsonl(Path(data) / "odds" / "final" / f"20{day}.jsonl"):
            if is_final(row):
                out[day, int(row["venue"]), int(row["no"])] = row
    return out


def lead_rows(rows, finals, target):
    """確定の行の締切の target ± TOLERANCE_MINUTES 分前に取れた行を (day(YYMMDD), 場, レース) → 行 にする。"""
    out = {}
    for row in rows:
        key = row["day"][2:], int(row["venue"]), int(row["no"])
        if key not in finals:
            continue
        # 取得のあとに締切が遅れたレースがあるので、確定の行の締切を実際の締切とする
        closes = _page_time(finals[key]["day"], finals[key]["page_deadline"])
        minutes = (closes - datetime.fromisoformat(row["captured_at"])).total_seconds() / 60
        if abs(minutes - target) <= TOLERANCE_MINUTES:
            out[key] = row
    return out


def lead_stats(items, min_prob, min_ev):
    """(レース, 確率, その時点のオッズ, 確定オッズ) の並びを、その時点のオッズで選んで払戻で精算する。"""
    rows, picks, ratios, ev_at, ev_final = [], set(), [], [], []
    for race, probs, at, final in items:
        rows.append(settle(race, "単勝", probs, at, min_prob, min_ev))
        for n in _choose(probs, at, min_prob, min_ev):
            picks.add((race.day, race.venue, race.no, int(n)))
            ratios.append(final[n] / at[n])
            ev_at.append(probs[n] * at[n])
            ev_final.append(probs[n] * final[n])
    out = summarize(rows) | {"races": len(rows), "picks": picks}
    out["ratio"] = float(np.median(ratios)) if ratios else float("nan")
    out["ev_at"] = float(np.mean(ev_at)) if ev_at else float("nan")
    out["ev_final"] = float(np.mean(ev_final)) if ev_final else float("nan")
    return out


def overlap(a, b):
    return len(a & b)


def lead_report(data, finals, races, win, weight):
    """表4。races はすべて確定の行があるレース、win はその1着確率。weight は混合の重み。"""
    days = sorted(
        d
        for d in {r.day for r in races}
        if any((Path(data) / "odds" / sub / f"20{d}.jsonl").exists() for _, _, sub in POINTS)
    )
    keys = [(r.day, r.venue, r.no) for r in races]

    # 時点 → [(レース, 1着確率, 市場の確率, その時点のオッズ, 確定オッズ)]
    points, counts = {}, []
    for name, target, sub in (*POINTS, ("確定", None, "final")):
        if target is None:
            rows = finals
        else:
            paths = (Path(data) / "odds" / sub / f"20{d}.jsonl" for d in days)
            rows = lead_rows([row for path in paths for row in load_jsonl(path)], finals, target)
        items = points[name] = []
        found = 0
        for race, key, p in zip(races, keys, win):
            if race.day not in days or key not in rows:
                continue
            found += 1
            at = _odds_array(rows[key]["odds"], "単勝")
            if at is None:
                continue
            final = np.array([float(finals[key]["odds"].get("単勝", {}).get(_key(t)) or 0) for t in TICKETS["単勝"]])
            items.append((race, p, market_probs(rows[key]["odds"], "単勝"), at, final))
        counts.append([name, found, len(items)])

    print("# 締切前のオッズで単勝を選び、払戻で精算した場合\n")
    print(f"- 対象の日: {', '.join('20' + d for d in days)}")
    print(f"- 混合（今）のモデルの重み: {weight}\n")
    print(table(["時点", "行があったレース", "全艇そろったレース"], counts))

    def stats(name, source, min_prob, min_ev):
        chosen = [(r, p if source == "今のモデル" else mix(p, q, weight), at, f) for r, p, q, at, f in points[name]]
        return lead_stats(chosen, min_prob, min_ev)

    rows = []
    for source, rule in LEAD_RULES.items():
        baseline = stats("確定", source, *rule)["picks"]
        for name in points:
            r = stats(name, source, *rule)
            rows.append(
                [source, name, r["races"], r["bets"], r["hits"], r["cost"], r["back"], roi(r), f"{r['ratio']:.3f}"]
                + [f"{r['ev_at']:.3f}", f"{r['ev_final']:.3f}", overlap(r["picks"], baseline)]
            )
    print("## 表4a: 単勝、締切前のオッズで選んで払戻で精算\n")
    header = ["買い方", "時点", "レース数", "点数", "的中数", "購入額", "払戻額", "回収率", "確定÷時点の中央値"]
    header += ["確率×時点オッズ 平均", "確率×確定オッズ 平均", "確定で選んだ買い目との重なり"]
    print(table(header, rows))

    rows = []
    for min_prob in MIN_PROBS:
        for min_ev in MIN_EVS:
            cells = [min_prob, min_ev]
            for name in ("5分前", "2分前"):
                r = stats(name, "今のモデル", min_prob, min_ev)
                cells += [r["bets"], roi(r)]
            rows.append(cells)
    print("## 表4b（参考）: 単勝・今のモデルの下限 × しきい値\n")
    print(table(["下限", "しきい値", "5分前 点数", "5分前 回収率", "2分前 点数", "2分前 回収率"], rows))


def main(data, since, until, lead=False):
    since, until = since[2:], until[2:]
    races = load(data)
    train = [r for r in races if r.day < since]
    window = [r for r in races if since <= r.day <= until]
    finals = final_rows(data, sorted({r.day for r in window}))
    odds_map = {key: row["odds"] for key, row in finals.items()}
    test = [r for r in window if (r.day, r.venue, r.no) in odds_map]
    first_days, second_days = split_days({r.day for r in test})
    in_first = np.array([r.day in first_days for r in test])
    void = np.array([bool(r.void) for r in test])

    period = Period(train, test, False)
    win = period.test[0]
    pairs = {"今のモデル": pair_probs(win, period.current()), "S3": pair_probs(win, period.second_stage(3, 1)[1])}

    # 券種ごとに、全組のオッズがそろうレースの番号、オッズ、市場の確率、当たった組
    used = {}
    for kind in KINDS:
        arrays = [_odds_array(odds_map[r.day, r.venue, r.no], kind) for r in test]
        index = np.array([n for n, a in enumerate(arrays) if a is not None])
        odds = np.array([arrays[n] for n in index])
        q = (1 / odds) / (1 / odds).sum(1, keepdims=True)
        hit = np.array([TICKETS[kind].index(next(iter(test[n].payouts[kind]))) for n in index])
        used[kind] = index, odds, q, hit

    if lead:
        index, _, q, hit = used["単勝"]
        choose = in_first[index] & ~void[index]
        lead_report(data, finals, test, win, choose_weight(win[index][choose], q[choose], hit[choose]))
        return

    print(f"# 確定オッズで選んで買った場合の検証 (20{since}〜20{until})\n")
    print(f"- 前半の日: {', '.join('20' + d for d in first_days)}")
    print(f"- 後半の日: {', '.join('20' + d for d in second_days)}")
    print(f"- 学習したレース数: {len(train)}")
    print(f"- 対象のレース数: 前半 {in_first.sum()} / 後半 {(~in_first).sum()}")
    print(f"- 確定オッズの行がなくて除いたレース数: {len(window) - len(test)}")
    print(
        f"- 返還艇があって表1・表3から除いたレース数: 前半 {(void & in_first).sum()} / 後半 {(void & ~in_first).sum()}"
    )
    for kind in KINDS:
        print(f"- 全組がそろわず除いたレース数（{kind}）: {len(test) - len(used[kind][0])}")

    # 表1。probs[券種][出どころ] は表2でも使う
    rows, probs, weights = [], {}, {}
    for kind in KINDS:
        index, odds, q, hit = used[kind]
        models = {"今のモデル": win} if kind == "単勝" else {m: pairs[m][kind] for m in MODELS}
        choose, score = in_first[index] & ~void[index], ~in_first[index] & ~void[index]
        market = _losses(q[score], hit[score])
        cells = {"市場": f"{market.mean():.4f}"}
        probs[kind] = {}
        for name, p in models.items():
            p = p[index]
            w = weights[kind, name] = choose_weight(p[choose], q[choose], hit[choose])
            blend = mix(p, q, w)
            label = "混合（今）" if name == "今のモデル" else "混合（S3）"
            probs[kind][name], probs[kind][label] = p, blend
            loss = _losses(blend[score], hit[score])
            cells[name] = f"{_losses(p[score], hit[score]).mean():.4f}"
            cells[label] = f"{loss.mean():.4f} (w={w})"
            cells[label + "−市場"] = diff(loss, market)
        columns = ("市場", *MODELS, "混合（今）", "混合（S3）", "混合（今）−市場", "混合（S3）−市場")
        rows.append([kind, int(score.sum()), *(cells.get(c, "-") for c in columns)])
    print("\n## 表1: 当たった組の対数損失（後半の日）\n")
    print(table(["券種", "レース数", *columns], rows))

    def settled(kind, source, min_prob, min_ev):
        index, odds, _, _ = used[kind]
        return np.array(
            [settle(test[n], kind, p, o, min_prob, min_ev) for n, p, o in zip(index, probs[kind][source], odds)]
        )

    def halves(kind, rows_):
        first = in_first[used[kind][0]]
        return summarize(rows_[first]), summarize(rows_[~first])

    chosen_rows, grid_rows, seconds = [], [], []
    for kind in KINDS:
        for source in probs[kind]:
            grid = {(mp, ev): halves(kind, settled(kind, source, mp, ev)) for mp in MIN_PROBS for ev in MIN_EVS}
            for (mp, ev), (a, b) in grid.items():
                grid_rows.append([kind, source, mp, ev, a["bets"], roi(a), b["bets"], roi(b)])
            best = choose_rule({k: a for k, (a, _) in grid.items()})
            if best is None:
                chosen_rows.append([kind, source, "該当なし"] + ["-"] * 9)
                continue
            a, b = grid[best]
            seconds.append(b)
            chosen_rows.append(
                [kind, source, *best, a["bets"], a["hits"], roi(a)]
                + [b["bets"], b["hits"], b["cost"], b["back"], roi(b)]
            )
    print("## 表2a: 前半で選んだしきい値を後半で評価\n")
    header = ["券種", "確率", "下限", "しきい値", "前半 点数", "前半 的中", "前半 回収率"]
    header += ["後半 点数", "後半 的中", "後半 購入額", "後半 払戻額", "後半 回収率"]
    print(table(header, chosen_rows))

    rows = []
    for kind in ("2連単", "2連複"):
        all_rows = settled(kind, "今のモデル", *CURRENT_RULE)
        for name, r in zip(("前半", "後半", "全体"), (*halves(kind, all_rows), summarize(all_rows))):
            rows.append([kind, name, r["bets"], r["hits"], r["cost"], r["back"], roi(r)])
    print("## 表2b（参考）: 今の通知ルールと同じしきい値（今のモデル、下限0.3、しきい値1.5）\n")
    print(table(["券種", "期間", "点数", "的中", "購入額", "払戻額", "回収率"], rows))

    rows = []
    for kind in KINDS:
        index, odds, _, _ = used[kind]
        kept = [(test[n], o) for n, o in zip(index, odds) if not void[n]]
        bands = [np.array([band(v) for v in o]) for _, o in kept]
        for b, label in enumerate(ODDS_BANDS[1]):
            # 確率を1、下限0、しきい値0にして、帯に入る組をすべて買う
            r = summarize(
                [settle(race, kind, (bs == b).astype(float), o, 0.5, 0) for (race, o), bs in zip(kept, bands)]
            )
            rows.append([kind, label, r["bets"], r["hits"], roi(r)])
        r = summarize([settle(race, kind, np.ones(len(o)), o, 0, 0) for race, o in kept])
        rows.append([kind, "全組", r["bets"], r["hits"], roi(r)])
    print("## 表3: 確定オッズの帯の全組を買った回収率（期間全体）\n")
    print(table(["券種", "確定オッズ", "組数", "的中数", "回収率"], rows))

    if any(r["roi"] - r["margin"] > 1 for r in seconds):
        verdict = f"儲かるルールがある（{sum(r['roi'] - r['margin'] > 1 for r in seconds)}通り）"
    elif any(r["roi"] > 1 for r in seconds):
        verdict = "可能性は残る"
    else:
        verdict = "ない"
    print(f"## 判定\n\n{verdict}\n")

    print("## 表2c（参考。選び直しには使わない）\n")
    header = ["券種", "確率", "下限", "しきい値", "前半 点数", "前半 回収率", "後半 点数", "後半 回収率"]
    print(table(header, grid_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--since", required=True, help="YYYYMMDD")
    parser.add_argument("--until", required=True, help="YYYYMMDD")
    parser.add_argument("--lead", action="store_true", help="締切前のオッズで単勝を選ぶ表だけを出す")
    args = parser.parse_args()
    main(args.data, args.since, args.until, args.lead)
