"""第三者の1週間ぶんのサンプルで、3連単の確率・単勝の歪みと票の少なさを確かめる。

python -I experiments/sample_check.py サンプルの data ディレクトリ

-I では experiments のほかのモジュールを import できないので、取り分や回収率の数行はここにも書く。
データは信頼できない入力なので csv モジュールでだけ読み、何も書かない。
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

KINDS = ("trifecta", "trio", "exacta", "quinella", "win")  # 確定オッズに値がある券種
NAMES = {"trifecta": "3連単", "trio": "3連複", "exacta": "2連単", "quinella": "2連複", "win": "単勝"}
NAMES |= {"wide": "拡連複", "place": "複勝"}
UNORDERED = {"trio", "quinella", "quinella_place", "wide"}
VOID_CODES = {"14", "15", "16"}  # 返還になる艇の着順欄のコード。返還票数との一致を表1で数える
CAP_TENTHS = 99990  # 公式の表示の上限 9999 倍
FLOOR = 0.002  # 取り分の下限。手元の実験(final_odds)と同じ
HIT_FLOOR = 1e-4  # 対数をとる当たり目の確率の下限
MATCH_MIN = 0.99  # 表1の一致がこれ未満の券種があれば、そこで止める
RULE = (0.05, 1.1)  # ev_map の単勝のルール。q の下限と q × 確定オッズのしきい値
STAKES = (100, 500, 1000, 5000, 10000)  # 選んだ艇1つに足す金額(円)
MINUTES = ("30", "20", "10", "5", "0")


def parse_odds(text):
    """実際のオッズなら float、番兵の値(発売なし・票なし・表示の上限・未観測・欠場)なら None。"""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if 0 < value < 9999 else None


def shares(odds):
    """組 → オッズの文字列 から、オッズの逆数に比例する取り分を作る。"""
    inverse = {c: 1 / v for c, t in odds.items() if (v := parse_odds(t)) is not None}
    total = sum(inverse.values())
    return {c: v / total for c, v in inverse.items()}


def win_and_pair(probs):
    """組の確率から (1着の艇の確率, 2連単の組の確率)。組は着順のタプルで、2連単か3連単。"""
    win, pair = defaultdict(float), defaultdict(float)
    for combo, p in probs.items():
        win[combo[0]] += p
        pair[combo[:2]] += p
    return dict(win), dict(pair)


def odds_tenths(net, votes):
    """控除率25%、0.1未満切り捨て、下限1.0のオッズを10倍の整数で返す。"""
    return max(15 * net // (2 * votes), 10)


def shown_tenths(tenths):
    """公式のオッズ表示。1000倍以上は整数に切り捨て、9999倍が上限。払戻はこの切り捨てを受けない。"""
    return min(tenths if tenths < 10000 else tenths // 10 * 10, CAP_TENTHS)


def stake_back(net, votes, chosen, winner, yen):
    """chosen の艇に yen 円ずつ足したとき、当たりの艇 winner の払戻(円)。"""
    if winner not in chosen:
        return 0
    added = yen // 100
    return odds_tenths(net + added * len(chosen), votes.get(winner, 0) + added) * yen // 10


def _rows(data, name):
    with (Path(data) / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def _combo(kind, text):
    parts = tuple(int(x) for x in text.replace("=", "-").split("-"))
    return tuple(sorted(parts)) if kind in UNORDERED else parts


def load(data):
    """表ごとに (レース, 券種) で引ける辞書にする。"""
    out = {name: defaultdict(dict) for name in ("votes", "odds", "payouts", "snapshots")}
    tables = (("votes", "votes_combos_final", "votes"), ("odds", "odds_combos_final", "odds"))
    for key, name, column in (*tables, ("payouts", "payouts", "payout_yen")):
        for row in _rows(data, name):
            kind, value = row["bet_type"], row[column]
            out[key][row["race_id"], kind][_combo(kind, row["combination"])] = value if key == "odds" else int(value)
    for row in _rows(data, "odds_trifecta_snapshots"):
        out["snapshots"][row["race_id"], row["minutes_before"]][_combo("trifecta", row["combination"])] = row["odds"]
    out["totals"] = {
        (r["race_id"], r["bet_type"]): tuple(int(r[c]) for c in ("total_votes", "refund_votes", "net_votes"))
        for r in _rows(data, "votes_type_totals")
    }
    out["void"], out["order"] = defaultdict(set), defaultdict(dict)
    for row in _rows(data, "results_boats"):
        boat, place = int(row["boat_no"]), row["place_number"]
        if place in VOID_CODES:
            out["void"][row["race_id"]].add(boat)
        elif place in ("1", "2"):
            out["order"][row["race_id"]][int(place)] = boat
    out["refunded"] = {race for (race, _), t in out["totals"].items() if t[1]} | set(out["void"])
    return out


def check_integrity(d):
    """(券種, 返還のあるレースか) → 比べた組、一致した組、当たり目、払戻が確定オッズと一致した当たり目。

    確定オッズは総票数から欠場艇の票を引いた数で、返還のあるレースの払戻は返還をすべて引いた票数で計算する。
    返還のあるレースは、返還艇を含まない組だけを比べ、払戻は純票の計算と比べる。
    """
    out = defaultdict(lambda: {"combos": 0, "matched": 0, "hits": 0, "paid": 0})
    for (race, kind), odds in d["odds"].items():
        if kind not in KINDS or (race, kind) not in d["totals"]:
            continue
        refunded = race in d["refunded"]
        cell = out[kind, refunded]
        (total, _, net), votes = d["totals"][race, kind], d["votes"].get((race, kind), {})
        absent = sum(votes.get(c, 0) for c, text in odds.items() if text == "欠場")
        for combo, text in odds.items():
            if d["void"].get(race, set()).intersection(combo):
                continue
            try:
                shown = round(float(text) * 10)
            except ValueError:
                shown = None
            cell["combos"] += 1
            cell["matched"] += shown == (
                shown_tenths(odds_tenths(total - absent, votes[combo])) if votes.get(combo) else 0
            )
        for combo, yen in d["payouts"].get((race, kind), {}).items():
            cell["hits"] += 1
            if refunded:
                cell["paid"] += bool(votes.get(combo)) and odds_tenths(net, votes[combo]) * 10 == yen
            else:
                value = parse_odds(odds.get(combo, ""))
                cell["paid"] += value is not None and round(value * 10) == shown_tenths(yen // 10)
    return dict(out)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def mean_margin(values):
    """レースごとの値の平均と95%の幅。"""
    v = np.asarray(values)
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def roi(rows):
    """レースごとの (購入額, 払戻額) から (回収率, 95%の幅)。ev.summarize と同じ式。"""
    cost, back = np.array(rows).T
    r = back.sum() / cost.sum()
    return r, 1.96 * np.sqrt(((back - r * cost) ** 2).sum()) / cost.sum()


def _boats(probs, floor=FLOOR):
    """1着の確率の辞書を6艇の配列にし、下限を掛けて合計1にする。"""
    p = np.maximum([probs.get(b, 0) for b in range(1, 7)], floor)
    return p / p.sum()


def _pct(x):
    return f"{x:.2%}"


def report_integrity(d):
    """表1を出し、整合が悪い券種がなければ True。"""
    got = check_integrity(d)
    print("## 問い1: 整合\n")
    rows, ok = [], True
    for kind in KINDS:
        for refunded in (False, True):
            c = got.get((kind, refunded))
            if c is None:
                continue
            rate, paid = c["matched"] / c["combos"], c["paid"] / c["hits"] if c["hits"] else 0.0
            ok &= refunded or min(rate, paid) >= MATCH_MIN
            cells = [c["combos"], c["matched"], _pct(rate), c["hits"], c["paid"], _pct(paid)]
            rows.append([NAMES[kind], "あり" if refunded else "なし", *cells])
    header = [
        "券種",
        "返還",
        "比べた組",
        "確定オッズが票数の計算と一致",
        "割合",
        "当たり目",
        "払戻が一致(返還ありは純票の計算と)",
        "割合",
    ]
    print(table(header, rows))
    sums = sum(sum(d["votes"].get(k, {}).values()) != t[0] for k, t in d["totals"].items())
    refunds = 0
    absent = {race for (race, _), odds in d["odds"].items() if "欠場" in odds.values()}
    for (race, kind), (_, refund, _) in d["totals"].items():
        void = d["void"].get(race, set())
        votes = d["votes"].get((race, kind), {})
        # 複勝も単勝も、返還票は返還艇を含む組の票の合計になるはず
        refunds += refund != sum(n for c, n in votes.items() if void.intersection(c))
    print(f"- 組の票数の合計が券種の総票数と違う(レース, 券種): {sums} / {len(d['totals'])}")
    print(f"- 返還票数が、着順欄のコードから決めた返還艇の組の票数と違う(レース, 券種): {refunds}")
    print(f"- 返還のあるレース: {len(d['refunded'])}(うち欠場艇のあるレース {len(absent)})\n")
    return ok


def _probability_races(d):
    """返還がなく、1・2着と3連単・2連単の確定オッズがあるレース。"""
    for race, order in sorted(d["order"].items()):
        if race in d["refunded"] or len(order) < 2:
            continue
        if d["odds"].get((race, "trifecta")) and d["odds"].get((race, "exacta")):
            yield race, order[1], order[2]


def report_accuracy(d):
    def from_odds(race, kind):
        return win_and_pair(shares(d["odds"][race, kind]))

    def from_votes(race, kind):
        votes = d["votes"][race, kind]
        return win_and_pair({c: n / sum(votes.values()) for c, n in votes.items()})

    print("## 問い2: 3連単と2連単の確率の対数損失(返還のないレース)\n")
    rows, reopen = [], []
    for source, make in (("確定オッズ", from_odds), ("票数の比", from_votes)):
        losses, floored = defaultdict(list), 0
        races = list(_probability_races(d))
        for race, first, second in races:
            for kind in ("exacta", "trifecta"):
                win, pair = make(race, kind)
                for target, p in (("1着の艇", win.get(first, 0)), ("2連単の組", pair.get((first, second), 0))):
                    floored += p < HIT_FLOOR
                    losses[target, kind].append(-np.log(max(p, HIT_FLOOR)))
        for target in ("1着の艇", "2連単の組"):
            two, three = np.array(losses[target, "exacta"]), np.array(losses[target, "trifecta"])
            mean, margin = mean_margin(three - two)
            if source == "確定オッズ":
                reopen.append(mean + margin < 0)
            cells = [len(races), f"{two.mean():.4f}", f"{three.mean():.4f}", f"{mean:+.4f} ±{margin:.4f}"]
            rows.append([source, target, *cells])
        print(f"- {source}: 当たり目の確率を下限 {HIT_FLOOR} に持ち上げた回数 {floored}")
    print("\n" + table(["確率の元", "当てる対象", "レース数", "2連単から", "3連単から", "3連単 − 2連単(±95%)"], rows))
    print(f"判定: 3連単のオッズを記録する案は{'開き直す' if all(reopen) else '終わりにする'}\n")


def report_drift(d):
    print("## 問い3: 3連単から作る1着の確率は確定までにどれだけ動くか(返還のないレース)\n")
    finals = {
        race: _boats(win_and_pair(shares(d["odds"][race, "trifecta"]))[0], 0) for race, _, _ in _probability_races(d)
    }
    rows = []
    for minutes in MINUTES:
        moves, drift, within = [], [], []
        for race, final in finals.items():
            early = shares(d["snapshots"].get((race, minutes), {}))
            if not early:
                continue
            p = _boats(win_and_pair(early)[0], 0)
            both = (p > 0) & (final > 0)
            moves.extend(np.abs(np.log(final[both] / p[both])))
            clipped = np.maximum(p, FLOOR) / np.maximum(p, FLOOR).sum()
            drift.append(np.sum(final[final > 0] * np.log(final[final > 0] / clipped[final > 0])))
            within.extend((final > 0) & (np.abs(p / np.where(final > 0, final, 1) - 1) <= 0.2))
        cells = [f"{np.median(moves):.4f}", f"{np.mean(drift):.4f}", f"{np.mean(within):.1%}"]
        rows.append([f"{minutes}分前", len(drift), len(moves), *cells])
    header = ["時点", "レース数", "艇数", "確定÷時点の対数の絶対値の中央値", "q のずれ(KL の平均)", "確定の±20%の艇"]
    print(table(header, rows))


def _win_market(d, race):
    """(2連単の30組がそろう1着の確率, 単勝の6艇の確定オッズ)。そろわなければ None。ev_map の使うレースと同じ条件。"""
    exacta = d["odds"].get((race, "exacta"), {})
    win = [parse_odds(d["odds"].get((race, "win"), {}).get((b,), "")) for b in range(1, 7)]
    if sum(parse_odds(t) is not None for t in exacta.values()) != 30 or None in win:
        return None
    return _boats(win_and_pair(shares(exacta))[0], 0), np.array(win)


def report_win_rule(d):
    print("## 問い4: 単勝を q ≥ 0.05 かつ q × 確定オッズ > 1.1 で買う\n")
    bets = []
    for race in sorted(d["order"]):
        market, paid = _win_market(d, race), d["payouts"].get((race, "win"))
        if market is None or not paid:
            continue
        q, odds = market
        chosen = [b + 1 for b in np.flatnonzero((q >= RULE[0]) & (q * odds > RULE[1]))]
        bets.append((race, q, chosen, paid))
    rows = []
    for yen in (0, *STAKES):
        settled, hits, expected = [], 0, 0.0
        for race, q, chosen, paid in bets:
            if not chosen:
                continue
            void = d["void"].get(race, set())
            stake = yen or 100
            live = [b for b in chosen if b not in void]
            back = stake * (len(chosen) - len(live))
            for (winner,), payout in paid.items():
                if winner not in live:
                    continue
                hits += 1
                if yen:
                    net, votes = d["totals"][race, "win"][2], d["votes"][race, "win"]
                    back += stake_back(net, {c[0]: n for c, n in votes.items()}, live, winner, yen)
                else:
                    back += payout
            expected += sum(q[b - 1] for b in live)
            settled.append((stake * len(chosen), back))
        r, margin = roi(settled)
        points = sum(len(c) for _, _, c, _ in bets)
        label = f"{yen:,}円を足して再計算" if yen else "払戻の表(100円、自分の票の影響なし)"
        rows.append([label, len(settled), points, hits, f"{hits / expected:.3f}", f"{r:.2%} ±{margin:.2%}"])
    print(f"- 対象のレース: {len(bets)}(2連単の30組と単勝の6艇の確定オッズがそろう)\n")
    print(table(["精算", "買ったレース", "点数", "的中数", "的中数÷qの合計", "回収率"], rows))


def report_votes(d):
    print("## 問い5: レースごとの返還を引いた票数\n")
    rows = []
    for kind in ("win", "place", "exacta", "quinella", "trifecta"):
        net = np.array([t[2] for (_, k), t in d["totals"].items() if k == kind and t[2] > 0])
        median, low = np.median(net), np.quantile(net, 0.1)
        cells = [len(net), f"{median:,.0f}", f"{low:,.0f}", _pct(1 / median), _pct(1 / low)]
        rows.append([NAMES[kind], *cells])
    header = ["券種", "レース数", "中央値(票)", "下位1割の点(票)", "100円が総票に占める割合(中央値)", "同(下位1割)"]
    print(table(header, rows))


def report_ceiling(d):
    print("## 問い6: 確定の単勝オッズが、確定の q の ±20% に入る艇(返還のないレース)\n")
    within, medians = defaultdict(list), defaultdict(list)
    for race, _, _ in _probability_races(d):
        market = _win_market(d, race)
        if market is None:
            continue
        two, odds = market
        three = _boats(win_and_pair(shares(d["odds"][race, "trifecta"]))[0], 0)
        for name, q in (("2連単", two), ("3連単", three)):
            # share_map の表Qと同じ定義: |0.75 / q ÷ 確定オッズ − 1|
            off = np.abs(0.75 / (np.maximum(q, FLOOR) / np.maximum(q, FLOOR).sum()) / odds - 1)
            within[name].append(np.mean(off <= 0.2))
            medians[name].extend(off)
    rows = [
        [k, len(v), len(medians[k]), f"{np.mean(v):.1%}", f"{np.median(medians[k]):.3f}"] for k, v in within.items()
    ]
    print(table(["q の元", "レース数", "艇数", "±20%に入る艇", "ずれの中央値"], rows))
    mean, margin = mean_margin(np.subtract(within["3連単"], within["2連単"]))
    print(f"- ±20%に入る艇の割合の差(3連単 − 2連単、レースごと): {mean:+.2%} ±{margin:.2%}")


def main(data):
    d = load(data)
    days = sorted({race[:8] for race in d["order"]})
    print(f"# 第三者の1週間のサンプルで確かめる ({days[0]}〜{days[-1]})\n")
    if not report_integrity(d):
        print("整合しないので、問い2以降は出さない")
        return
    report_accuracy(d)
    report_drift(d)
    report_win_rule(d)
    report_votes(d)
    report_ceiling(d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    main(parser.parse_args().data)
