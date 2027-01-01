"""確定だけの日で「2連単から逆算した確率 → 単勝の取り分」の写し方を学び、締切前の確率に当てる。

python -m experiments.share_map data --since 20261201 --until 20261231 --split 20261216

--split より前が評価する期間、以降で2分前のオッズがない日が選ぶ期間、ある日が締切前の期間。
"""

import argparse
from pathlib import Path

import numpy as np

from experiments.final_odds import (
    ESTIMATED,
    FLOOR,
    GS,
    POINTS,
    TOPS,
    _clip,
    _odds,
    blend_votes,
    buy_order,
    collect,
    cross_validate,
    error,
    estimate_votes,
    fit,
    implied_win,
    picked,
    quality,
    read_points,
    shares,
)
from experiments.final_rules import final_rows, table
from experiments.second_place import diff
from zeebra.races import load

FORMS = {"写す（傾き1つ）": False, "写す（艇番ごと）": True}  # 名前 → 艇番ごとの係数を持つか
MAPPED_VOTES = "写して寄せる（票数）"


def apply_map(q, a, b):
    """p_i ∝ exp(a[i] + b[i] log q_i)。合計1で、どの艇も FLOOR 以上にする。"""
    score = a + b * np.log(np.maximum(q, FLOOR))
    p = np.exp(score - score.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    low = np.zeros(p.shape, bool)
    # 下限で持ち上げた分を残りの艇から引く。引いた結果が下限を割る艇がなくなるまで繰り返す
    while (new := (p < FLOOR) & ~low).any():
        low |= new
        rest = np.where(low, 0, p)
        left = 1 - FLOOR * low.sum(1, keepdims=True)
        p = np.where(low, FLOOR, rest * left / rest.sum(1, keepdims=True))
    return p


def fit_map(q, f, by_lane):
    """Σ f log(f/p) のレース平均が最小の (a, b) をニュートン法で求める。a[0] は 0。"""
    log_q = np.log(np.maximum(q, FLOOR))[:, :, None]
    if by_lane:
        eye = np.broadcast_to(np.eye(6), (len(q), 6, 6))
        x = np.concatenate([eye[:, :, 1:], eye * log_q], axis=2)
    else:
        x = log_q
    theta = np.r_[np.zeros(5), np.ones(6)] if by_lane else np.ones(1)
    for _ in range(100):
        score = x @ theta
        p = np.exp(score - score.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        grad = np.einsum("ri,rik->k", p - f, x) / len(q)
        if np.linalg.norm(grad) < 1e-9:
            if by_lane:
                return np.r_[0.0, theta[:5]], theta[5:]
            return np.zeros(6), np.full(6, theta[0])
        mean = np.einsum("ri,rik->rk", p, x)
        hess = (np.einsum("ri,rik,ril->kl", p, x, x) - mean.T @ mean) / len(q)
        theta = theta - np.linalg.solve(hess, grad)
    raise RuntimeError(f"写し方の学習が収束しませんでした（勾配のノルム {np.linalg.norm(grad):.2e}）")


def split_periods(days, lead_days, split):
    """日(YYMMDD)を (評価する期間, 選ぶ期間, 締切前の期間) に分ける。"""
    later = [d for d in days if d >= split]
    return (
        [d for d in days if d < split],
        [d for d in later if d not in lead_days],
        [d for d in later if d in lead_days],
    )


def final_only(finals, days):
    """days のうち使えるレースの (q, f, 確定の単勝オッズ)。"""
    rows = []
    for key in sorted(finals):
        if key[0] not in days:
            continue
        odds, q = _odds(finals[key], "単勝"), implied_win(finals[key])
        if (odds > 0).all() and q is not None:
            rows.append((q, shares(odds), odds))
    return tuple(np.array(v) for v in zip(*rows))


def kl(f, p):
    """レースごとの Σ f log(f/p)。error と違い f=0 の艇があってもよい。"""
    return np.where(f > 0, f * np.log(np.where(f > 0, f, 1) / _clip(p)), 0).sum(1)


def accuracy(f, p, final):
    """(誤差の平均, ±20%に入る艇の真偽値, ずれの中央値)。p は下限を掛けた取り分(final_odds の表Bと同じ扱い)。"""
    off = np.abs(0.75 / p / final - 1)
    return f"{error(f, p).mean():.4f}", off <= 0.2, f"{np.median(off):.3f}"


def coefficients(by_lane, a, b):
    if not by_lane:
        return f"b={b[0]:.3f}"
    return "a=" + " ".join(f"{v:.2f}" for v in a) + "; b=" + " ".join(f"{v:.2f}" for v in b)


def votes_blend(d, q):
    """blend_votes の G を、final_odds と同じく残りの日で選ぶ。q は寄せる先。(取り分, 選んだ G)。"""

    def predict(x, c):
        return blend_votes(x["s"], x["q"], x["N"], c[0])

    p, chosen = np.zeros_like(d["s"]), []
    for day in sorted(set(d["day"])):
        test = d["day"] == day
        train, held = ({**{k: v[m] for k, v in d.items()}, "q": q[m]} for m in (~test, test))
        median = np.nanmedian(train["N"])
        for part in (train, held):
            part["N"] = np.where(np.isnan(part["N"]), median, part["N"])
        best = fit(predict, [(g,) for g in GS], train)
        p[test] = _clip(predict(held, best))
        chosen.append(f"G={best[0]}")
    return p, " / ".join(chosen)


def winner_ratio(d, mask):
    """買った艇の 1着の数 ÷ q_final の合計。成績のある艇だけで、返還艇は除く。"""
    hits, expected = 0, 0.0
    for race, q_final, row in zip(d["race"], d["q_final"], mask):
        if race is None:
            continue
        for b in np.flatnonzero(row):
            if b + 1 not in race.void:
                hits += (int(b) + 1,) in race.payouts["単勝"]
                expected += q_final[b]
    return hits / expected if expected else float("nan")


def main(data, since, until, split):
    since, until, split = since[2:], until[2:], split[2:]
    odds_dir = Path(data) / "odds"
    stems = sorted(p.stem[2:] for p in (odds_dir / "final").glob("*.jsonl"))
    days = [d for d in stems if since <= d <= until]
    lead = {d for d in days if (odds_dir / "lead2" / f"20{d}.jsonl").exists()}
    eval_days, select_days, lead_days = split_periods(days, lead, split)

    finals_only = final_rows(data, eval_days + select_days)
    evaluation, selection, both = (
        final_only(finals_only, d) for d in (eval_days, select_days, eval_days + select_days)
    )

    _, finals, points = read_points(data, f"20{lead_days[0]}", f"20{lead_days[-1]}")
    results = {(r.day, r.venue, r.no): r for r in load(data) if r.day in lead_days}
    votes = {
        name: {key: estimate_votes(_odds(row, "単勝")) for key, row in rows.items()}
        for name, rows in (*points.items(), ("確定", finals))
    }
    sets = {}
    for name in POINTS:
        by_key = votes[name] | {("確定", k): v for k, v in votes["確定"].items()}
        sets[name], _ = collect(points[name], finals, by_key, results)

    print(f"# 2連単の確率から単勝の取り分への写し方 (20{since}〜20{until})\n")
    for label, part, races_ in (("評価する期間", eval_days, evaluation), ("選ぶ期間", select_days, selection)):
        print(f"- {label}: 20{part[0]}〜20{part[-1]}（{len(part)}日、{len(races_[0])}レース）")
    print(f"- 締切前の期間: {', '.join('20' + d for d in lead_days)}（成績のあるレース {len(results)}）\n")

    rows = []
    for name, d in sets.items():
        known = np.array([r is not None for r in d["race"]])
        winner = np.array([next(iter(r.payouts["単勝"]))[0] - 1 for r in d["race"][known]])
        now, last = (-np.log(_clip(d[k][known])[np.arange(known.sum()), winner]) for k in ("q", "q_final"))
        off = np.abs(np.divide(d["q"], d["q_final"], out=np.full_like(d["q"], np.inf), where=d["q_final"] > 0) - 1)
        rows.append(
            [name, len(d["s"]), f"{kl(d['q_final'], d['q']).mean():.4f}", f"{(off <= 0.2).mean():.1%}"]
            + [f"{error(d['f'], _clip(d['s'])).mean():.4f}", int(known.sum())]
            + [f"{now.mean():.4f}", f"{last.mean():.4f}", diff(now, last)]
        )
    print("## 表P: 締切前の q は確定の q に近いか\n")
    header = ["時点", "レース数", "q のずれ", "q が±20%の艇", "単勝の取り分そのままのずれ", "成績のあるレース"]
    print(table([*header, "1着の −log q", "1着の −log 確定q", "差"], rows))

    q, f, final = evaluation
    rows = []
    for name, by_lane in {"2連単の市場": None, **FORMS}.items():
        if by_lane is None:
            p, coef = _clip(q), "-"
        else:
            a, b = fit_map(selection[0], selection[1], by_lane)
            p, coef = apply_map(q, a, b), coefficients(by_lane, a, b)
        loss, within, median = accuracy(f, p, final)
        if by_lane:
            ceiling = f"{within.mean():.1%}"
        rows.append([name, len(q), q.size, loss, f"{within.mean():.1%}", median, coef])
    print("## 表Q: 確定の q を知っているとした場合（選ぶ期間で学び、評価する期間で測る）\n")
    print(table(["形", "レース数", "艇数", "誤差の平均", "±20%に入る艇", "ずれの中央値", "係数"], rows))

    maps = {name: fit_map(both[0], both[1], by_lane) for name, by_lane in FORMS.items()}
    rows, estimates, within_by_day = [], {}, {}
    for point in ESTIMATED:
        d = sets[point]
        base = cross_validate(d, True)
        ways = {name: base[name] for name in ("そのまま", "2連単の市場", "寄せる（票数）")}
        for name, by_lane in FORMS.items():
            ways[name] = apply_map(d["q"], *maps[name]), coefficients(by_lane, *maps[name])
        ways[MAPPED_VOTES] = votes_blend(d, ways["写す（艇番ごと）"][0])
        estimates[point] = ways
        day_list = sorted(set(d["day"]))
        for name, (p, chosen) in ways.items():
            loss, within, median = accuracy(d["f"], p, d["final"])
            by_day = [within[d["day"] == x].mean() for x in day_list]
            within_by_day[point, name] = by_day, within.mean()
            by_day_cells = [f"{v:.1%}" for v in by_day]
            rows.append([point, name, len(p), p.size, loss, f"{within.mean():.1%}", median, chosen, *by_day_cells])
    print("## 表B2: 締切前の見積もりの正確さ（写し方は確定だけの日すべてで学ぶ）\n")
    header = ["時点", "見積もり方", "レース数", "艇数", "誤差の平均", "±20%に入る艇", "ずれの中央値", "選ばれた値"]
    print(table([*header, *(f"±20% 20{x}" for x in lead_days)], rows))

    rows, day_rows, candidates = [], [], []
    for point, ways in estimates.items():
        d = sets[point]
        day_list = sorted(set(d["day"]))
        for name, (p, _) in ways.items():
            order = buy_order(d["q"], 0.75 / p)
            for top in TOPS:
                mask = picked(d, order, round(top * d["s"].size))
                ratio = winner_ratio(d, mask)
                rows.append([point, name, f"{top:.0%}", *quality(d, mask), f"{ratio:.3f}"])
                if top == 0.1:
                    ev = d["q_final"] * d["final"]
                    means = [ev[mask & (d["day"] == x)[:, None]].mean() for x in day_list]
                    day_rows.append([point, name, *(f"{v:.3f}" for v in means)])
                    if point != "15分前" and name in (*FORMS, MAPPED_VOTES) and min(means) > 1 and 0.8 <= ratio <= 1.2:
                        candidates.append(f"{point} {name}")
    print("## 表C2: 買い目の質\n")
    header = ["時点", "見積もり方", "上位", "点数", "確定で見た期待値の平均", "確定÷時点の中央値", "成績のある点数"]
    print(table([*header, "回収率", "その時点で票のない艇", "1着の数÷確定qの合計"], rows))
    print("## 表C2（上位10%の日ごとの、確定で見た期待値の平均）\n")
    print(table(["時点", "見積もり方", *("20" + x for x in lead_days)], day_rows))

    print("## 読み方の判定\n")
    d = sets["5分前"]
    drift, plain = kl(d["q_final"], d["q"]).mean(), error(d["f"], _clip(d["s"])).mean()
    settled = "ほぼ決まっている" if drift <= plain / 3 else "決まっていない"
    print(f"- (a) 5分前の q のずれ {drift:.4f}、そのままのずれの3分の1 {plain / 3:.4f}: {settled}")
    for point in ("5分前", "2分前"):
        base_days, base_all = within_by_day[point, "寄せる（票数）"]
        better = [
            name
            for name in (*FORMS, MAPPED_VOTES)
            if all(x > y for x, y in zip(within_by_day[point, name][0], base_days))
            and within_by_day[point, name][1] - base_all >= 0.03
        ]
        print(f"- (b) {point}: " + (f"写すと正確になる（{', '.join(better)}）" if better else "ならない"))
    print(f"- (c) 上限（確定の q を知っている場合の、写す（艇番ごと）の±20%）: {ceiling}")
    found = f"候補がある（{', '.join(candidates)}）" if candidates else "ない"
    print(f"- (d) 締切前に選んでも期待値が1を超える候補: {found}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--since", required=True, help="YYYYMMDD")
    parser.add_argument("--until", required=True, help="YYYYMMDD")
    parser.add_argument("--split", required=True, help="YYYYMMDD。この日より前が評価する期間")
    args = parser.parse_args()
    main(args.data, args.since, args.until, args.split)
