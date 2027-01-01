"""締切前のオッズから単勝の確定オッズを見積もり、正確さと買い目の質を比べる。

python -m experiments.final_odds data --since 20261230 --until 20261231

取り分は1艇に入った票の割合。単勝の取り分は (1/オッズ) に比例する。
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from experiments.final_rules import final_rows, lead_rows, roi, table
from zeebra.daily import load_jsonl
from zeebra.ev import settle_picks, summarize
from zeebra.races import load
from zeebra.tickets import TICKETS

# 時点の名前 → (締切の何分前, odds/ の下のディレクトリ)。古い順
POINTS = {"60分前": (60, "lead60"), "15分前": (15, "lead15"), "5分前": (5, ""), "2分前": (2, "lead2")}
ESTIMATED = ("15分前", "5分前", "2分前")  # 見積もる時点。15分前は参考
MAX_VOTES = 20000
LAMBDAS = tuple(i / 20 for i in range(21))
GS = (25, 50, 100, 200, 400, 800, 1600)  # あとから入る票の見込み
GAMMAS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
FLOOR = 0.002  # 見積もった取り分の下限
MIN_Q = 0.05  # 買う候補にする艇の1着の確率の下限
TOPS = (0.05, 0.1, 0.2)
BANDS = ((0.8, 1.0, 1.2, 1.5), ("<0.8", "0.8–1.0", "1.0–1.2", "1.2–1.5", "1.5+"))
STAKES = (100, 500, 1000, 2000)


def estimate_votes(odds):
    """単勝の6艇のオッズを再現する最小の総票数と各艇の票数。見つからなければ None。"""
    tenths = np.rint(np.asarray(odds) * 10).astype(int)
    if not tenths.any():
        return None
    total = np.arange(1, MAX_VOTES + 1)[:, None]
    k = np.maximum(tenths, 10)
    # floor(15N / 2n) = k となる n の範囲。最低オッズ 1.0 は、計算上 1.0 未満も含む
    low = np.where(tenths > 0, 15 * total // (2 * (k + 1)) + 1, 0)
    high = np.where(tenths > 10, 15 * total // (2 * k), np.where(tenths > 0, total, 0))
    ok = (low <= high).all(1) & (low.sum(1) <= total[:, 0]) & (high.sum(1) >= total[:, 0])
    if not ok.any():
        return None
    n = int(ok.argmax())
    counts, rest = low[n].copy(), n + 1 - low[n].sum()
    for i in range(6):
        add = min(rest, high[n, i] - low[n, i])
        counts[i] += add
        rest -= add
    return n + 1, counts


def shares(odds):
    """オッズの逆数に比例する取り分。オッズ0は票なし。全部0なら None。"""
    v = np.divide(1, odds, out=np.zeros(len(odds)), where=odds > 0)
    return v / v.sum() if v.any() else None


def _odds(row, kind):
    by_kind = row["odds"].get(kind, {})
    return np.array([float(by_kind.get("-".join(map(str, t))) or 0) for t in TICKETS[kind]])


def implied_win(row):
    """2連単のオッズから逆算した1着の確率。票のない組は取り分0。30組すべて0なら None。"""
    s = shares(_odds(row, "2連単"))
    return None if s is None else np.bincount([i - 1 for i, _ in TICKETS["2連単"]], weights=s, minlength=6)


def blend(s, q, lam):
    return (1 - lam) * s + lam * q


def blend_votes(s, q, votes, g, gamma=1.0):
    qg = q**gamma
    qg = qg / qg.sum(1, keepdims=True)
    n = votes[:, None]
    return (n * s + g * qg) / (n + g)


def _clip(p):
    p = np.maximum(p, FLOOR)
    return p / p.sum(1, keepdims=True)


def error(f, p):
    """レースごとの Σ f log(f / 見積もり)。"""
    return (f * np.log(f / _clip(p))).sum(1)


def fit(predict, candidates, data):
    return min(candidates, key=lambda c: error(data["f"], predict(data, c)).mean())


def lane_factors(f, base):
    """艇番ごとに掛ける倍率。掛けて正規化した取り分と f の誤差が最小になる値を反復で求める。"""
    c = np.ones(6)
    for _ in range(200):
        p = _clip(base) * c
        c *= f.mean(0) / (p / p.sum(1, keepdims=True)).mean(0)
    return c


def buy_order(q, odds):
    """q >= MIN_Q でオッズのある艇を、q × オッズの大きい順に並べた番号(レース×6を平らにしたもの)。"""
    score = (q * odds).ravel()
    eligible = np.flatnonzero((q.ravel() >= MIN_Q) & (odds.ravel() > 0))
    return eligible[np.argsort(-score[eligible], kind="stable")]


def diluted(total, count, bet):
    """総票数 total、その艇の票数 count に bet 票を足したときのオッズ(切り捨て前)。"""
    return 0.75 * (total + bet) / (count + bet)


def read_points(data, since, until):
    """締切前と確定の両方のファイルがある日の、(日, 確定の行, 時点 → 行) を返す。"""
    odds = Path(data) / "odds"
    names = sorted(p.stem for p in (odds / "final").glob("*.jsonl") if since <= p.stem <= until)
    days = [d[2:] for d in names if any((odds / sub / f"{d}.jsonl").exists() for _, sub in POINTS.values())]
    finals = final_rows(data, days)
    points = {}
    for name, (target, sub) in POINTS.items():
        rows = [row for d in days for row in load_jsonl(odds / sub / f"20{d}.jsonl")]
        points[name] = lead_rows(rows, finals, target)
    return days, finals, points


def collect(rows, finals, votes, results):
    """1つの時点で見積もりと評価に使うレースを配列にまとめる。"""
    out, skipped = [], {"確定の単勝がそろわない": 0, "単勝が全艇0": 0, "2連単が全組0": 0}
    for key in sorted(rows):
        final = _odds(finals[key], "単勝")
        s, q, q_final = shares(_odds(rows[key], "単勝")), implied_win(rows[key]), implied_win(finals[key])
        if not (final > 0).all():
            skipped["確定の単勝がそろわない"] += 1
        elif s is None:
            skipped["単勝が全艇0"] += 1
        elif q is None or q_final is None:
            skipped["2連単が全組0"] += 1
        else:
            now, last = votes[key], votes.get(("確定", key))
            out.append(
                {
                    "day": key[0],
                    "race": results.get(key),
                    "s": s,
                    "q": q,
                    "f": shares(final),
                    "at": _odds(rows[key], "単勝"),
                    "final": final,
                    "q_final": q_final,
                    "N": np.nan if now is None else now[0],
                    "N_final": np.nan if last is None else last[0],
                    "n_final": np.zeros(6) if last is None else last[1],
                }
            )
    return {k: np.array([r[k] for r in out]) for k in out[0]}, skipped


def methods(use_votes):
    """見積もり方の名前 → (予測する関数, 候補, 候補の名前)。"""
    out = {
        "そのまま": (lambda d, c: d["s"], [()], ()),
        "2連単の市場": (lambda d, c: d["q"], [()], ()),
        "寄せる（重み1つ）": (lambda d, c: blend(d["s"], d["q"], c[0]), [(x,) for x in LAMBDAS], ("λ",)),
    }
    if use_votes:
        out["寄せる（票数）"] = (
            lambda d, c: blend_votes(d["s"], d["q"], d["N"], c[0]),
            [(g,) for g in GS],
            ("G",),
        )
        out["寄せる（票数+傾き）"] = (
            lambda d, c: blend_votes(d["s"], d["q"], d["N"], *c),
            list(product(GS, GAMMAS)),
            ("G", "γ"),
        )
    return out


def cross_validate(d, use_votes):
    """日を1日ずつ評価に回し、残りの日で値を選ぶ。見積もり方 → (見積もった取り分, 選んだ値の文字列)。"""
    ways = methods(use_votes)
    base = "寄せる（票数+傾き）" if use_votes else "寄せる（重み1つ）"
    extra = base.removesuffix("）") + "+艇番）"
    out = {name: np.zeros_like(d["s"]) for name in (*ways, extra)}
    chosen = {name: [] for name in out}
    for day in sorted(set(d["day"])):
        test = d["day"] == day
        train = {k: v[~test] for k, v in d.items()}
        held = {k: v[test] for k, v in d.items()}
        # 票数が不明のレースは、学習する日の中央値で代える
        median = np.nanmedian(train["N"]) if use_votes else np.nan
        for part in (train, held):
            part["N"] = np.where(np.isnan(part["N"]), median, part["N"])
        for name, (predict, candidates, labels) in ways.items():
            best = fit(predict, candidates, train)
            out[name][test] = _clip(predict(held, best))
            chosen[name].append(", ".join(f"{label}={v}" for label, v in zip(labels, best)) or "-")
            if name == base:
                c = lane_factors(train["f"], predict(train, best))
                out[extra][test] = _clip(_clip(predict(held, best)) * c)
                chosen[extra].append("艇番の倍率 " + " ".join(f"{v:.2f}" for v in c))
    return {name: (p, " / ".join(chosen[name])) for name, p in out.items()}


def picked(d, order, count):
    """順番の上位 count 艇を、レース×6の真偽値にする。"""
    mask = np.zeros(d["s"].size, bool)
    mask[order[:count]] = True
    return mask.reshape(d["s"].shape)


def quality(d, mask):
    ev = (d["q_final"] * d["final"])[mask]
    seen = mask & (d["at"] > 0)
    ratio = np.median(d["final"][seen] / d["at"][seen]) if seen.any() else np.nan
    settled, used = [], 0
    for race, row in zip(d["race"], mask):
        if race is None:
            continue
        boats = np.flatnonzero(row)
        used += len(boats)
        settled.append(settle_picks(race, [{"kind": "単勝", "ticket": str(b + 1), "yen": 100} for b in boats]))
    r = summarize(settled)
    return [
        int(mask.sum()),
        f"{ev.mean():.3f}",
        "-" if np.isnan(ratio) else f"{ratio:.3f}",
        used,
        roi(r),
        int((mask & (d["at"] == 0)).sum()),
    ]


def main(data, since, until):
    days, finals, points = read_points(data, since, until)
    results = {(r.day, r.venue, r.no): r for r in load(data) if r.day in days}

    # votes[時点][(day, 場, レース)] → estimate_votes の結果
    votes = {
        name: {key: estimate_votes(_odds(row, "単勝")) for key, row in rows.items()}
        for name, rows in (*points.items(), ("確定", finals))
    }
    every = [v for by_key in votes.values() for v in by_key.values()]
    unknown = sum(v is None for v in every) / len(every)
    up, strict, pairs, chains, whole = 0, 0, 0, 0, 0
    for key in finals:
        seq = [by_key[key][0] for by_key in votes.values() if by_key.get(key) is not None]
        steps = np.diff(seq)
        up, strict, pairs = up + (steps >= 0).sum(), strict + (steps > 0).sum(), pairs + len(steps)
        chains, whole = chains + (len(steps) > 0), whole + (len(steps) > 0 and (steps >= 0).all())
    use_votes = up / pairs >= 0.8 and unknown <= 0.3

    print(f"# 締切前のオッズから単勝の確定オッズを見積もる (20{days[0]}〜20{days[-1]})\n")
    print(f"- 対象の日: {', '.join('20' + d for d in days)}")
    print(f"- 確定の行があるレース数: {len(finals)}（うち成績のあるレース {len(finals.keys() & results.keys())}）")
    print("- 時点ごとの行があるレース数: " + ", ".join(f"{n} {len(r)}" for n, r in points.items()))
    print("\n## 表A: 票数の見積もり（最小の総票数。1票=100円）\n")
    print(f"- 隣り合う時点の組で票数が減っていない割合: {up / pairs:.1%}（増えている割合 {strict / pairs:.1%}）")
    print(f"- 全時点を通して一度も減らないレースの割合: {whole / chains:.1%}")
    print(f"- 不明の割合: {unknown:.1%}")
    print(f"- 票数を使う見積もり: {'作る' if use_votes else '作らない'}\n")
    rows = []
    for name, by_key in votes.items():
        n = np.array([v[0] for v in by_key.values() if v is not None])
        ratio = [v[0] / votes["確定"][k][0] for k, v in by_key.items() if v and votes["確定"].get(k)]
        p10, p50, p90 = np.percentile(n, [10, 50, 90])
        cells = [f"{v:,.0f}票 / {v * 100:,.0f}円" for v in (p50, p10, p90)]
        rows.append([name, len(by_key), len(by_key) - len(n), *cells, f"{np.median(ratio):.3f}"])
    print(table(["時点", "レース数", "不明", "中央値", "10%点", "90%点", "確定に対する割合の中央値"], rows))

    sets, estimates, skips = {}, {}, []
    for name in ESTIMATED:
        by_key = votes[name] | {("確定", k): v for k, v in votes["確定"].items()}
        sets[name], skipped = collect(points[name], finals, by_key, results)
        skips.append([name, len(sets[name]["s"]), *skipped.values()])
        estimates[name] = cross_validate(sets[name], use_votes)
    print("## 使ったレース\n")
    print(table(["時点", "使ったレース", *(f"除外: {k}" for k in skipped)], skips))

    rows, losses = [], {}
    for name, d in sets.items():
        for way, (p, chosen) in estimates[name].items():
            loss = losses[name, way] = error(d["f"], p).mean()
            off = np.abs(0.75 / p / d["final"] - 1)
            rows.append(
                [
                    name,
                    way,
                    len(p),
                    p.size,
                    f"{loss:.4f}",
                    f"{(off <= 0.2).mean():.1%}",
                    f"{np.median(off):.3f}",
                    chosen,
                ]
            )
    print("## 表B: 見積もりの正確さ\n")
    header = ["時点", "見積もり方", "レース数", "艇数", "誤差の平均", "±20%に入る艇", "ずれの中央値"]
    print(table([*header, "選ばれた値（評価する日の順）"], rows))

    rows, tops = [], {}
    for name, d in sets.items():
        ways = {"基準（q × その時点のオッズ）": d["at"]} | {w: 0.75 / p for w, (p, _) in estimates[name].items()}
        for way, odds in ways.items():
            order = buy_order(d["q"], odds)
            for top in TOPS:
                mask = picked(d, order, round(top * d["s"].size))
                if top == 0.1:
                    tops[name, way] = mask
                rows.append([name, way, f"{top:.0%}", *quality(d, mask)])
    print("## 表C: 買い目の質\n")
    header = ["時点", "順番", "上位", "点数", "確定で見た期待値の平均", "確定÷時点の中央値", "成績のある点数"]
    print(table([*header, "回収率", "その時点で票のない艇"], rows))

    print("## 表D: 見積もった期待値の当たり具合\n")
    rows = []
    for name in ("5分前", "2分前"):
        d = sets[name]
        way = min(estimates[name], key=lambda w: losses[name, w])
        guess = d["q"] * 0.75 / estimates[name][way][0]
        band = np.searchsorted(BANDS[0], guess, side="right")
        actual = d["q_final"] * d["final"]
        for b, label in enumerate(BANDS[1]):
            hit = band == b
            mean = f"{actual[hit].mean():.3f}" if hit.any() else "-"
            rows.append([name, way, label, int(hit.sum()), mean])
    print(table(["時点", "見積もり方", "見積もった期待値", "艇数", "確定で見た期待値の平均"], rows))

    if use_votes:
        print("## 表E: 自分の賭け金でオッズが下がる幅（上位10%の買い目）\n")
        print("各賭け金の欄は「下がった後÷元のオッズの中央値 / 10%点 / 確定で見た期待値の平均」。\n")
        rows = []
        for (name, way), mask in tops.items():
            d = sets[name]
            known = mask & ~np.isnan(d["N_final"])[:, None]
            total = np.broadcast_to(d["N_final"][:, None], mask.shape)[known]
            count, final, q = d["n_final"][known], d["final"][known], d["q_final"][known]
            cells = [name, way, int(known.sum()), int(mask.sum() - known.sum()), f"{(q * final).mean():.3f}"]
            for yen in STAKES:
                # 払戻と同じく0.1単位に切り捨て、最低1.0
                after = np.maximum(1, np.floor(diluted(total, count, yen // 100) * 10 + 1e-9) / 10)
                p10, p50 = np.percentile(after / final, [10, 50])
                cells.append(f"{p50:.2f} / {p10:.2f} / {(q * after).mean():.3f}")
            rows.append(cells)
        header = ["時点", "順番", "点数", "票数不明で除く", "足さない期待値", *(f"{y:,}円" for y in STAKES)]
        print(table(header, rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--since", required=True, help="YYYYMMDD")
    parser.add_argument("--until", required=True, help="YYYYMMDD")
    args = parser.parse_args()
    main(args.data, args.since, args.until)
