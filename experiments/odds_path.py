"""60分前・15分前・5分前のオッズの動きとレースの属性から、確定オッズと確定の q を回帰で見積もる。

python -m experiments.odds_path data --since 20261230 --until 20270102

q は2連単のオッズから逆算した1着の確率。各日を、それより前の日だけで学習して見積もる。
"""

import argparse
from pathlib import Path

import numpy as np

from experiments.final_odds import FLOOR, MIN_Q, _clip, _odds, blend_votes, estimate_votes, read_points, shares
from experiments.final_rules import band, roi, table
from experiments.walk_forward import choose_votes_weight, notify_records
from zeebra.ev import load_odds, settle_picks, summarize
from zeebra.notify import RULE
from zeebra.races import load
from zeebra.tickets import _WINS, TICKETS

KINDS = ("単勝", "2連単", "2連複")
PENALTIES = (1, 10, 100, 1000, 10000)  # リッジの罰則の候補。学習が1日だけなら中央の値
VENUES = 24
TOP = 0.1  # 見積もった期待値の上位の割合
EXACTA = TICKETS["2連単"]
# 券種ごとの、組 × 2連単の組 の「その並びならその組が的中する」行列
WINS = {k: np.array([[_WINS[k](t, order) for order in EXACTA] for t in TICKETS[k]], float) for k in KINDS}


def _names(kind):
    names = ["log5分前オッズ", "5分前÷15分前", "15分前÷60分前", "15分前なし", "60分前なし", "取り分", "人気順"]
    if kind == "単勝":
        names += ["log(q÷取り分)", "qの変化", "qの変化なし"]
    if kind == "2連複":
        names += ["log(2連単の確率÷取り分)"]
    names += ["log票数", "レース番号"]
    names += [f"場{v}" for v in range(1, VENUES + 1)] + [f"先頭{b}" for b in range(1, 7)]
    return names


NAMES = {kind: _names(kind) for kind in KINDS}


def _change(now, before):
    """(log(now/before), 欠けなら1)。どちらかが0の組は欠け。"""
    ok = (now > 0) & (before > 0)
    return np.log(np.where(ok, now, 1) / np.where(ok, before, 1)), (~ok).astype(float)


def _win_probs(row):
    """(2連単の30組の取り分, 1着の確率)。行がないか全組0なら (None, None)。"""
    exacta = None if row is None else shares(_odds(row, "2連単"))
    return (None, None) if exacta is None else (exacta, WINS["単勝"] @ exacta)


def _features(kind, key, row5, row15, row60):
    """5分前までの行だけから作る、組 × 説明変数。5分前に使えない組の行にも値は入る。"""
    now = _odds(row5, kind)
    before = [np.zeros_like(now) if r is None else _odds(r, kind) for r in (row15, row60)]
    (d15, miss15), (d60, miss60) = _change(now, before[0]), _change(before[0], before[1])
    share = shares(now)
    share = np.zeros_like(now) if share is None else share
    rank = 1 + (share[None, :] > share[:, None]).sum(1)
    log_share = np.log(np.maximum(share, FLOOR))
    columns = [np.log(np.where(now > 0, now, 1)), d15, d60, miss15, miss60, share, rank]
    exacta, q = _win_probs(row5)
    if kind == "単勝":
        _, q15 = _win_probs(row15)
        log_q = np.log(np.maximum(q, FLOOR))
        moved = np.zeros(6) if q15 is None else log_q - np.log(np.maximum(q15, FLOOR))
        columns += [log_q - log_share, moved, np.full(6, float(q15 is None))]
    if kind == "2連複":
        columns += [np.log(np.maximum(WINS[kind] @ exacta, FLOOR)) - log_share]
    # 票数の逆算は6艇の単勝にしか使えないので、どの券種も単勝の票数でレースの売れ方を表す
    votes = estimate_votes(_odds(row5, "単勝"))
    columns += [np.full(len(now), np.nan if votes is None else np.log(votes[0])), np.full(len(now), key[2])]
    venue = np.tile(np.eye(VENUES)[key[1] - 1], (len(now), 1))
    first = np.eye(6)[[t[0] - 1 for t in TICKETS[kind]]]
    return np.column_stack([*columns, venue, first])


def build(kind, finals, points):
    """使える組を並べた配列の辞書。X は5分前まで、y は log(確定÷5分前)。excluded は外した数。"""
    excluded = {"5分前の行がないレース": 0, "2連単か単勝が全組0のレース": 0, "5分前が0か欠け": 0, "確定が0か欠け": 0}
    parts = {k: [] for k in ("X", "y", "day", "race", "key", "o5", "final", "prob", "prob_final", "ticket")}
    for number, key in enumerate(sorted(finals)):
        row5 = points["5分前"].get(key)
        if row5 is None:
            excluded["5分前の行がないレース"] += 1
            continue
        exacta, _ = _win_probs(row5)
        exacta_final, _ = _win_probs(finals[key])
        if exacta is None or exacta_final is None or (kind == "単勝" and shares(_odds(row5, kind)) is None):
            excluded["2連単か単勝が全組0のレース"] += 1
            continue
        now, final = _odds(row5, kind), _odds(finals[key], kind)
        use = (now > 0) & (final > 0)
        excluded["5分前が0か欠け"] += int((now == 0).sum())
        excluded["確定が0か欠け"] += int(((now > 0) & (final == 0)).sum())
        x = _features(kind, key, row5, points["15分前"].get(key), points["60分前"].get(key))
        parts["X"].append(x[use])
        parts["y"].append(np.log(final[use] / now[use]))
        parts["day"] += [key[0]] * use.sum()
        parts["race"] += [number] * use.sum()
        parts["key"] += [key] * use.sum()
        parts["o5"].append(now[use])
        parts["final"].append(final[use])
        parts["prob"].append((WINS[kind] @ exacta)[use])
        parts["prob_final"].append((WINS[kind] @ exacta_final)[use])
        parts["ticket"] += [t for t, u in zip(TICKETS[kind], use) if u]
    out = {k: np.concatenate(parts[k]) for k in ("X", "y", "o5", "final", "prob", "prob_final")}
    out |= {"day": np.array(parts["day"]), "race": np.array(parts["race"]), "key": parts["key"]}
    return out | {"ticket": parts["ticket"], "excluded": excluded}


def fit_ridge(x, y, penalty):
    """学習するデータの平均と標準偏差でそろえたリッジ回帰。欠けた値は平均で埋める。予測する関数を返す。"""
    known = ~np.isnan(x)
    mean = np.where(known, x, 0).sum(0) / np.maximum(known.sum(0), 1)

    def filled(values):
        return np.where(np.isnan(values), mean, values) - mean

    scale = filled(x).std(0)
    scale[scale < 1e-9] = 1
    z = filled(x) / scale
    w = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return lambda values: y.mean() + filled(values) / scale @ w


def choose_penalty(x, y, day):
    """学習する日のなかで1日ずつ外し、二乗誤差が最小の罰則を選ぶ。"""
    days = sorted(set(day))
    if len(days) < 2:
        return PENALTIES[len(PENALTIES) // 2]

    def loss(penalty):
        total = 0.0
        for d in days:
            out = day == d
            total += ((fit_ridge(x[~out], y[~out], penalty)(x[out]) - y[out]) ** 2).sum()
        return total

    return min(PENALTIES, key=loss)


def predict_days(x, y, day, chosen=None):
    """最初の日を除く各日を、それより前の日だけで学習して見積もる。日 → 予測。chosen には選んだ罰則を入れる。"""
    out = {}
    for d in sorted(set(day))[1:]:
        past = day < d
        penalty = choose_penalty(x[past], y[past], day[past])
        if chosen is not None:
            chosen[d] = penalty
        out[d] = fit_ridge(x[past], y[past], penalty)(x[day == d])
    return out


def metrics(estimate, final):
    """(確定の±20%に入る割合, |log(見積もり÷確定)| の中央値)。"""
    off = np.abs(estimate / final - 1)
    return float((off <= 0.2 + 1e-9).mean()), float(np.median(np.abs(np.log(estimate / final))))


def _cells(estimate, final, mask):
    if not mask.any():
        return ["-", "-"]
    within, median = metrics(estimate[mask], final[mask])
    return [f"{within:.1%}", f"{median:.3f}"]


def odds_estimates(kind, d, days, finals, points):
    """日 → {見積もり方: 確定オッズの見積もり}、と選んだ罰則。"""
    penalties = {}
    predicted = predict_days(d["X"], d["y"], d["day"], penalties)
    bands = np.array([band(v) for v in d["o5"]])
    out = {}
    for day in days:
        today, past = d["day"] == day, d["day"] < day
        o5 = d["o5"][today]
        median = np.median(d["y"][past])
        by_band = {b: np.median(d["y"][past & (bands == b)]) for b in set(bands[past])}
        ways = {
            "回帰": o5 * np.exp(predicted[day]),
            "5分前のまま": o5,
            "一定倍（前の日の中央値）": o5 * np.exp(median),
            "帯ごとの倍率": o5 * np.exp([by_band.get(b, median) for b in bands[today]]),
        }
        if kind == "単勝":
            ways["票数で寄せる"] = votes_blend(day, d, today, finals, points)
        else:
            ways["本番の一定倍"] = o5 * RULE["final_odds_ratio"]
        out[day] = ways
    return out, penalties


def votes_blend(day, d, today, finals, points):
    """いまの単勝の見積もり。G と、票数が不明のときの中央値は前の日だけで選ぶ。"""
    g, median = choose_votes_weight(day, points["5分前"], finals, {})
    keys = [k for k, t in zip(d["key"], today) if t]
    boats = np.array([t[0] - 1 for t, on in zip(d["ticket"], today) if on])
    estimate = {}
    for key in set(keys):
        row = points["5分前"][key]
        odds = _odds(row, "単勝")
        votes = estimate_votes(odds)
        total = np.array([median if votes is None else votes[0]], float)
        p = _clip(blend_votes(shares(odds)[None], _win_probs(row)[1][None], total, g))[0]
        estimate[key] = 0.75 / p
    return np.array([estimate[k][b] for k, b in zip(keys, boats)])


def candidates(kind, prob):
    return prob >= (MIN_Q if kind == "単勝" else RULE["min_prob"])


def report_kind(kind, d, days, finals, points, results):
    estimates, penalties = odds_estimates(kind, d, days, finals, points)
    ways = list(estimates[days[0]])
    pooled = np.isin(d["day"], days)
    joined = {w: np.concatenate([estimates[day][w] for day in days]) for w in ways}
    # joined は days の順に並ぶ。d の行も日の順なので、そのまま対応する
    final, prob = d["final"][pooled], d["prob"][pooled]

    print(f"## {kind}: 確定オッズの見積もり\n")
    print("- 外した数: " + ", ".join(f"{k} {v}" for k, v in d["excluded"].items()))
    print("- 選んだ罰則: " + ", ".join(f"20{k} {v}" for k, v in penalties.items()) + "\n")
    rows, wins = [], []
    for label, mask in [(f"20{x}", d["day"][pooled] == x) for x in days] + [("全体", np.ones(pooled.sum(), bool))]:
        chosen = mask & candidates(kind, prob)
        for way in ways:
            rows.append(
                [label, way, int(mask.sum()), *_cells(joined[way], final, mask)]
                + [int(chosen.sum()), *_cells(joined[way], final, chosen)]
            )
        if label != "全体":
            if not chosen.any():
                wins.append(False)
                continue
            scores = {w: metrics(joined[w][chosen], final[chosen]) for w in ways}
            others = [scores[w] for w in ways if w != "回帰"]
            model = scores["回帰"]
            wins.append(model[0] > max(o[0] for o in others) and model[1] < min(o[1] for o in others))
    header = ["日", "見積もり方", "組数", "±20%", "対数誤差の中央値", "候補の組数", "候補の±20%"]
    print(table([*header, "候補の対数誤差の中央値"], rows))

    rows, index_of = [], np.flatnonzero(pooled)
    confirmed = d["prob_final"][pooled] * final
    for way in ways:
        ev = prob * joined[way]
        top = np.zeros(len(ev), bool)
        for day in days:
            index = np.flatnonzero(d["day"][pooled] == day)
            top[index[np.argsort(-ev[index], kind="stable")[: round(TOP * len(index))]]] = True
        by_race = {}
        for n in np.flatnonzero(top):
            key = d["key"][index_of[n]]
            ticket = "-".join(map(str, d["ticket"][index_of[n]]))
            by_race.setdefault(key, []).append({"kind": kind, "ticket": ticket, "yen": 100})
        settled = [settle_picks(results[k], picks) for k, picks in by_race.items() if k in results]
        r = summarize(settled)
        rows.append([way, int(top.sum()), f"{confirmed[top].mean():.3f}", r["bets"], r["hits"], roi(r)])
    print(f"### {kind}: 見積もった期待値が上位{TOP:.0%}の組（参考）\n")
    header = ["見積もり方", "組数", "確定で見た期待値の平均", "成績のある組数", "的中数", "回収率"]
    print(table(header, rows))
    return all(wins), estimates


def q_arrays(finals, points):
    """問い3の単位(艇)の配列。X は5分前までの q、y は log(確定の q ÷ 5分前の q)。"""
    parts = {k: [] for k in ("X", "y", "day", "q", "final", "key", "boat")}
    excluded = 0
    for key in sorted(finals):
        _, q = _win_probs(points["5分前"].get(key))
        _, q_final = _win_probs(finals[key])
        if q is None or q_final is None:
            continue
        before = [_win_probs(points[n].get(key))[1] for n in ("15分前", "60分前")]
        q15, q60 = (np.zeros(6) if v is None else v for v in before)
        (d15, miss15), (d60, miss60) = _change(q, q15), _change(q15, q60)
        use = (q > 0) & (q_final > 0)
        excluded += int((~use).sum())
        parts["X"].append(np.column_stack([q, d15, d60, miss15, miss60, np.eye(6)])[use])
        parts["y"].append(np.log(q_final[use] / q[use]))
        parts["q"].append(q[use])
        parts["final"].append(q_final[use])
        parts["day"] += [key[0]] * use.sum()
        parts["key"] += [key] * use.sum()
        parts["boat"] += list(np.flatnonzero(use))
    out = {k: np.concatenate(parts[k]) for k in ("X", "y", "q", "final")}
    return out | {"day": np.array(parts["day"]), "key": parts["key"], "boat": parts["boat"], "excluded": excluded}


def report_q(finals, points, days, results):
    d = q_arrays(finals, points)
    penalties = {}
    predicted = predict_days(d["X"], d["y"], d["day"], penalties)
    rows, wins = [], []
    pooled = {"回帰": [], "5分前のまま": [], "final": [], "loss": {"回帰": [], "5分前のまま": []}}
    for day in [*days, None]:
        if day is None:
            final = np.concatenate(pooled["final"])
            ways = {w: np.concatenate(pooled[w]) for w in ("回帰", "5分前のまま")}
            losses = pooled["loss"]
        else:
            today = d["day"] == day
            keys = [k for k, t in zip(d["key"], today) if t]
            boats = np.array([b for b, t in zip(d["boat"], today) if t])
            q, final = d["q"][today], d["final"][today]
            raw = q * np.exp(predicted[day])
            normalized = np.zeros_like(raw)
            losses = {"回帰": [], "5分前のまま": []}
            for key in dict.fromkeys(keys):
                mine = np.array([k == key for k in keys])
                normalized[mine] = raw[mine] / raw[mine].sum()
                if key in results:
                    winner = next(iter(results[key].payouts["単勝"]))[0] - 1
                    for way, values in (("回帰", normalized), ("5分前のまま", q)):
                        full = np.zeros(6)
                        full[boats[mine]] = values[mine]
                        losses[way].append(-np.log(_clip(full[None])[0, winner]))
            ways = {"回帰": normalized, "5分前のまま": q}
            pooled["final"].append(final)
            for way in ways:
                pooled[way].append(ways[way])
                pooled["loss"][way] += losses[way]
        chosen = ways["5分前のまま"] >= MIN_Q
        for way, values in ways.items():
            loss = f"{np.mean(losses[way]):.4f}" if losses[way] else "-"
            rows.append(
                ["全体" if day is None else f"20{day}", way, len(final), *_cells(values, final, final > 0)]
                + [int(chosen.sum()), *_cells(values, final, chosen), len(losses[way]), loss]
            )
        if day is not None:
            model, plain = (metrics(ways[w][chosen], final[chosen]) for w in ("回帰", "5分前のまま"))
            wins.append(model[0] > plain[0] and model[1] < plain[1])
    print("## 問い3: 5分前の q を確定の q に近づける\n")
    print(f"- q が0で外した艇: {d['excluded']}")
    print("- 選んだ罰則: " + ", ".join(f"20{k} {v}" for k, v in penalties.items()) + "\n")
    header = [
        "日",
        "見積もり方",
        "艇数",
        "±20%",
        "対数誤差の中央値",
        "候補の艇数",
        "候補の±20%",
        "候補の対数誤差の中央値",
    ]
    print(table([*header, "成績のあるレース", "1着の対数損失"], rows))
    return all(wins)


def report_notify(arrays, estimates, days, races, data, finals):
    """通知ルールの買い目に、回帰の見積もりと実際の確定オッズを並べる。"""
    have = sorted({r.day for r in races} & set(days))
    records = notify_records(have, races, load_odds(Path(data) / "odds"), finals)
    rows, missing = [], 0
    for record in records:
        for key, picks, _ in record["races"]:
            for pick in picks:
                d = arrays[pick["kind"]]
                ticket = tuple(map(int, pick["ticket"].split("-")))
                index = [n for n, (k, t) in enumerate(zip(d["key"], d["ticket"])) if k == key and t == ticket]
                if not index:
                    missing += 1
                    continue
                position = int((d["day"][: index[0]] == record["day"]).sum())
                guess = estimates[pick["kind"]][record["day"]]["回帰"][position]
                ev = pick["prob"] * guess
                rows.append(
                    ["20" + record["day"], pick["kind"], f"{guess:.2f}", f"{d['final'][index[0]]:.1f}", f"{ev:.3f}"]
                    + [f"{pick['prob'] * d['final'][index[0]]:.3f}"]
                )
    kept = sum(float(r[4]) > RULE["min_ev"] for r in rows)
    real = sum(float(r[5]) > RULE["min_ev"] for r in rows)
    print("## 通知ルールの買い目（記述だけ）\n")
    print(f"- 対象の日: {', '.join('20' + d for d in have)}")
    print(f"- 買い目: {len(rows)}点（見積もりがなく除いた {missing}点）")
    print(f"- 見積もった期待値（モデルの確率 × 見積もった確定オッズ）が {RULE['min_ev']} を超える: {kept}点")
    print(f"- 実際の確定オッズで {RULE['min_ev']} を超える: {real}点\n")
    header = ["日", "券種", "見積もった確定オッズ", "確定オッズ", "見積もった期待値", "確定オッズでの期待値"]
    print(table(header, rows))


def main(data, since, until):
    _, finals, points = read_points(data, since, until)
    races = load(data)
    results = {(r.day, r.venue, r.no): r for r in races}
    days = sorted({k[0] for k in points["5分前"]})
    first, days = days[0], days[1:]

    print(f"# オッズの推移から確定オッズを見積もる (20{first}〜20{days[-1]})\n")
    print(f"- 学習だけに使う最初の日: 20{first}")
    print(f"- 評価する日: {', '.join('20' + d for d in days)}")
    print(f"- 成績のある評価の日: {', '.join('20' + d for d in days if any(k[0] == d for k in results))}\n")

    arrays, estimates, verdicts = {}, {}, {}
    for kind in KINDS:
        arrays[kind] = build(kind, finals, points)
        verdicts[kind], estimates[kind] = report_kind(kind, arrays[kind], days, finals, points, results)
    verdicts["q の補正"] = report_q(finals, points, days, results)
    report_notify(arrays, estimates, days, races, data, finals)

    print("## 判定\n")
    for name, won in verdicts.items():
        print(f"- {name}: {'改善した' if won else '改善なし'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--since", required=True, help="YYYYMMDD")
    parser.add_argument("--until", required=True, help="YYYYMMDD")
    args = parser.parse_args()
    main(args.data, args.since, args.until)
