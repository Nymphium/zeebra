"""単勝を締切前の単勝オッズなしで買える「艇番 × q の区間」の組があるかを調べる。

python -m experiments.ev_map data --since 20261201 --until 20261231 --split 20261216

q は2連単のオッズから逆算した1着の確率。--split より前の日を評価する期間、
以降で2分前のオッズがない日を選ぶ期間、ある日を締切前の期間にする。
"""

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.final_odds import read_points
from experiments.final_rules import _choose, _final_win_odds, exacta_win, final_rows, roi, settle, table
from experiments.second_place import diff
from zeebra.ev import summarize
from zeebra.races import load

EDGES = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)  # q の区間の境。境ちょうどは上の区間
BANDS = ("<0.05", "0.05–0.1", "0.1–0.2", "0.2–0.3", "0.3–0.5", "0.5–0.7", "0.7+")
Q_FLOOR = 0.002  # 対数をとる前の q の下限
BOATS_MIN = 200  # 買う組にする艇数の下限
EV_MIN = 1.05  # 買う組にする p × 確定オッズ の平均。これより大きい
PRIOR_RULE = (0.05, 1.1)  # これまでの買い方の q の下限としきい値


def calibrate(q, a, b):
    z = a + b * np.log(np.maximum(q, Q_FLOOR))
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def fit_calibration(q, hit, max_steps=100):
    """p_i ∝ exp(a[i] + b[i] log q_i)、a[0] = 0 の (a, b) をニュートン法で決める。hit は1着の艇の添字。"""
    n = len(q)
    x = np.zeros((n, 6, 11))
    boats = np.arange(6)
    x[:, boats[1:], boats[:5]] = 1
    x[:, boats, 5 + boats] = np.log(np.maximum(q, Q_FLOOR))
    won = x[np.arange(n), hit].mean(0)
    theta = np.r_[np.zeros(5), np.ones(6)]  # q そのままから始める
    for _ in range(max_steps):
        z = x @ theta
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        mean = np.einsum("ni,nik->nk", p, x)
        grad = mean.mean(0) - won
        if np.linalg.norm(grad) < 1e-8:
            return np.r_[0.0, theta[:5]], theta[5:]
        hessian = (np.einsum("ni,nik,nil->kl", p, x, x, optimize=True) - mean.T @ mean) / n
        theta = theta - np.linalg.solve(hessian, grad)
    raise RuntimeError(f"較正が収束しない（勾配のノルム {np.linalg.norm(grad):.2e}）")


def group_ids(q):
    """各艇の組の番号。(艇番 − 1) × 区間の数 + 区間の番号。q は (レース, 6艇)。"""
    return np.arange(6) * len(BANDS) + np.searchsorted(EDGES, q, side="right")


def group_name(g):
    boat, band = divmod(g, len(BANDS))
    return [boat + 1, BANDS[band]]


def _mean(values):
    return math.fsum(values) / len(values) if len(values) else float("nan")


def choose_groups(gid, value):
    """艇数が BOATS_MIN 以上で value の平均が EV_MIN より大きい組。"""
    out = []
    for g in np.unique(gid):
        values = value[gid == g]
        if len(values) >= BOATS_MIN and _mean(values) > EV_MIN:
            out.append(int(g))
    return out


def settle_boats(race, mask):
    """mask の艇の単勝を100円ずつ買って精算する。"""
    return settle(race, "単勝", mask.astype(float), np.ones(6), 0.5, 0)


def read_races(data, since, until):
    """使うレースの配列と、理由ごとの除いた数を返す。"""
    races = {(r.day, r.venue, r.no): r for r in load(data) if since <= r.day <= until}
    files = (Path(data) / "odds" / "final").glob("*.jsonl")
    finals = final_rows(data, sorted(p.stem[2:] for p in files if since <= p.stem[2:] <= until))
    skipped = {"成績がない": len(finals.keys() - races.keys()), "確定の行がない": len(races.keys() - finals.keys())}
    skipped |= {"2連単の全組がそろわない": 0, "確定の単勝が6艇そろわない": 0}
    used = []
    for key in sorted(finals.keys() & races.keys()):
        q, odds = exacta_win(finals[key]["odds"]), _final_win_odds(finals[key])
        if q is None:
            skipped["2連単の全組がそろわない"] += 1
        elif not (odds > 0).all():
            skipped["確定の単勝が6艇そろわない"] += 1
        else:
            used.append((key, races[key], q, odds))
    keys, found, q, odds = zip(*used)
    return list(keys), list(found), np.array(q), np.array(odds), skipped


def _bought(races, masks, index, values):
    """index のレースで masks の艇を買った結果と、買った艇の「的中数 ÷ values の合計」（返還艇を除く）。"""
    r = summarize([settle_boats(races[n], masks[n]) for n in index])
    total = sum(values[n, b] for n in index for b in np.flatnonzero(masks[n]) if b + 1 not in races[n].void)
    return r, f"{r['hits'] / total:.3f}" if total else "-"


def _result_cells(r):
    return [r["bets"], r["hits"], r["cost"], r["back"], roi(r)]


def _verdict(r, yes, maybe, no):
    if r["roi"] - r["margin"] > 1:
        return yes
    return maybe if r["roi"] > 1 else no


RESULT = ["点数", "的中数", "購入額", "払戻額", "回収率"]


def main(data, since, until, split):
    since, until, split = since[2:], until[2:], split[2:]
    keys, races, q, odds, skipped = read_races(data, since, until)
    day = np.array([k[0] for k in keys])
    pre_days = {d for d in set(day) if (Path(data) / "odds" / "lead2" / f"20{d}.jsonl").exists()}
    evaluate = day < split
    select = ~evaluate & ~np.isin(day, list(pre_days))
    periods = {"選ぶ期間": np.flatnonzero(select), "評価する期間": np.flatnonzero(evaluate)}
    void = np.array([bool(r.void) for r in races])
    winner = np.array([r.order[0] - 1 for r in races])

    print(f"# 艇番 × q の区間の地図 (20{since}〜20{until})\n")
    for name, index in [*periods.items(), ("締切前の期間", np.flatnonzero(np.isin(day, list(pre_days))))]:
        days = sorted(set(day[index]))
        print(
            f"- {name}: 20{days[0]}〜20{days[-1]} の {len(days)} 日、{len(index)} レース（返還艇あり {void[index].sum()}）"
        )
    for reason, count in skipped.items():
        print(f"- 除いたレース数（{reason}）: {count}")

    # 表0
    prior = np.zeros(q.shape, bool)
    for n in range(len(races)):
        prior[n, _choose(q[n], odds[n], *PRIOR_RULE)] = True
    rows = []
    for name in ("評価する期間", "選ぶ期間"):
        index = periods[name]
        r, ratio = _bought(races, prior, index, q)
        rows.append([name, len(index), *_result_cells(r), ratio])
        if name == "評価する期間":
            verdict_a = _verdict(
                r, "確定オッズで選ぶ単勝は、新しい日でも儲かる", "向きは同じだが確かではない", "再現しない"
            )
    print("\n## 表0: q ≥ 0.05 かつ q × 単勝の確定オッズ > 1.1\n")
    print(table(["期間", "レース数", *RESULT, "的中数 ÷ q の合計"], rows))
    print(f"判定 (a): {verdict_a}\n")

    # 較正は返還艇のないレースで行う
    fit = periods["選ぶ期間"][~void[periods["選ぶ期間"]]]
    a, b = fit_calibration(q[fit], winner[fit])
    p = calibrate(q, a, b)

    score = periods["評価する期間"][~void[periods["評価する期間"]]]
    loss_q = -np.log(np.maximum(q[score, winner[score]], Q_FLOOR))
    loss_p = -np.log(p[score, winner[score]])
    d = loss_p - loss_q
    better = d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d)) < 0
    print("## 表1: 較正（評価する期間、返還艇のないレース）\n")
    cells = [len(score), f"{loss_q.mean():.4f}", f"{loss_p.mean():.4f}", diff(loss_p, loss_q)]
    print(table(["レース数", "−log q", "−log p", "p − q"], [cells]))
    coefs = [[i + 1, f"{a[i]:+.3f}", f"{b[i]:.3f}"] for i in range(6)]
    print(table(["艇番", "a", "b"], coefs))
    print(f"判定 (b): {'較正すると2連単の市場より正確' if better else '変わらない'}\n")

    gid = group_ids(q)
    q_ev, p_ev = q * odds, p * odds
    live = np.array([[i + 1 not in r.void for i in range(6)] for r in races])
    hit = live & (winner[:, None] == np.arange(6))

    # 表2
    rows = []
    for g in range(6 * len(BANDS)):
        for name, index in periods.items():
            masks = (gid == g) & np.isin(np.arange(len(races)), index)[:, None]
            boats = int(masks.sum())
            if not boats:
                rows.append([*group_name(g), name, 0] + ["-"] * 8)
                continue
            r = summarize([settle_boats(races[n], masks[n]) for n in index])
            total, wins = q[masks & live].sum(), int(hit[masks].sum())
            cells = [f"{total:.1f}", wins, f"{wins / total:.3f}" if total else "-"]
            cells += [f"{_mean(q_ev[masks]):.3f}", f"{_mean(p_ev[masks]):.3f}", r["cost"], r["back"], roi(r)]
            rows.append([*group_name(g), name, boats, *cells])
    header = ["艇番", "q の区間", "期間", "艇数", "q の合計", "1着の数", "1着 ÷ q の合計"]
    header += ["q×オッズ 平均", "p×オッズ 平均", "購入額", "払戻額", "回収率"]
    print("## 表2: 組ごとの地図\n")
    print(table(header, rows))

    # 表3
    picked = periods["選ぶ期間"]
    chosen = choose_groups(gid[picked], p_ev[picked])
    print("## 表3: 買う組の評価\n")

    def group_row(g):
        values = p_ev[picked][gid[picked] == g]
        return [*group_name(g), len(values), f"{_mean(values):.3f}"]

    group_header = ["艇番", "q の区間", "選ぶ期間の艇数", "p×オッズ 平均"]
    buy = np.isin(gid, chosen)
    if not chosen:
        print("買う組はない。p × オッズ の平均が大きい順の上位5組:\n")
        top = sorted(np.unique(gid[picked]), key=lambda g: -_mean(p_ev[picked][gid[picked] == g]))[:5]
        print(table(group_header, [group_row(g) for g in top]))
        print("判定 (c): ない\n")
    else:
        print(table(group_header, [group_row(g) for g in chosen]))
        rows = []
        for name, index in periods.items():
            r, ratio = _bought(races, buy, index, p)
            values = p_ev[index][buy[index]]
            rows.append([name, len(index), *_result_cells(r), f"{_mean(values):.3f}", ratio])
        print(table(["期間", "レース数", *RESULT, "p×確定オッズ 平均", "的中数 ÷ p の合計"], rows))
        index = periods["評価する期間"]
        daily = [summarize([settle_boats(races[n], buy[n]) for n in index if day[n] == d]) for d in set(day[index])]
        print(f"評価する期間で回収率が100%を超えた日: {sum(r['roi'] > 1 for r in daily)} / {len(daily)} 日\n")
        # r は最後に回した評価する期間の結果
        verdict = _verdict(r, "締切前の単勝オッズを使わずに買える組がある", "候補（日数を増やして再評価）", "ない")
        print(f"判定 (c): {verdict}\n")

    # 表4
    print("## 表4: 締切前の q で組を決める\n")
    if not chosen or not pre_days:
        print("該当なし")
        return
    _, _, points = read_points(data, f"20{min(pre_days)}", f"20{until}")
    position = {key: n for n, key in enumerate(keys) if key[0] in pre_days}
    rows = []
    for name in ("5分前", "2分前", "確定"):
        index, masks, same = [], np.zeros(q.shape, bool), []
        for key, n in position.items():
            q_at = q[n] if name == "確定" else None
            if name != "確定" and key in points[name]:
                q_at = exacta_win(points[name][key]["odds"])
            if q_at is None:
                continue
            index.append(n)
            g = group_ids(q_at[None])[0]
            masks[n] = np.isin(g, chosen)
            same.extend(g == gid[n])
        r = summarize([settle_boats(races[n], masks[n]) for n in index])
        values = q_ev[masks]
        rows.append([name, len(index), r["bets"], r["hits"], roi(r), f"{_mean(values):.3f}", f"{np.mean(same):.1%}"])
    header = ["時点", "レース数", "点数", "的中数", "回収率", "q確定×確定オッズ 平均", "確定と同じ組の艇の割合"]
    print(table(header, rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--since", required=True, help="YYYYMMDD")
    parser.add_argument("--until", required=True, help="YYYYMMDD")
    parser.add_argument("--split", required=True, help="この日より前が評価する期間。YYYYMMDD")
    args = parser.parse_args()
    main(args.data, args.since, args.until, args.split)
