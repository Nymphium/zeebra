"""記録した締切前オッズと公式結果で、通知ルールの買い目の回収率を検証する。"""

import json
from pathlib import Path

import numpy as np

from zeebra.notify import fit_notifier, race_picks
from zeebra.schedule import notifiable


def load_odds(directory):
    """directory 配下の *.jsonl から (day(YYMMDD), venue, no) → odds 辞書を読む。

    record が通知の対象にしなかった行（notifiable でない行）は読まない。同一レースは後勝ち。
    shortcut: record を既定の5分前以外で動かした日は、早すぎる行の線引きが record とずれる。行に何分前かを残せば直せる。
    """
    out = {}
    directory = Path(directory)
    if not directory.exists():
        return out
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not notifiable(row):
                        continue
                    day = row["day"][2:] if len(row["day"]) == 8 else row["day"]
                    out[(day, int(row["venue"]), int(row["no"]))] = row["odds"]
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
    return out


def settle_picks(race, picks):
    """1レース分の買い目を精算し、(購入点数, 的中点数, 購入額, 払戻額) を返す。

    返還艇を含む買い目は購入額が戻るだけで、的中には数えない。
    shortcut: 特払い(的中者なし)は払戻0とみなす。bets.settle と同じ扱い。
    """
    hits = cost = back = 0
    for pick in picks:
        ticket = tuple(map(int, pick["ticket"].split("-")))
        cost += pick["yen"]
        if race.void.intersection(ticket):
            back += pick["yen"]
        elif payout := race.payouts.get(pick["kind"], {}).get(ticket, 0):
            hits += 1
            back += payout * pick["yen"] // 100
    return len(picks), hits, cost, back


def summarize(rows):
    """レースごとの (購入点数, 的中点数, 購入額, 払戻額) を合計し、回収率とその95%幅を足す。"""
    bets, hits, cost, back = np.array(rows).reshape(-1, 4).T
    total = int(cost.sum())
    roi = float(back.sum() / total) if total else 0.0
    margin = 1.96 * float(np.sqrt(((back - roi * cost) ** 2).sum())) / total if total else 0.0
    return {
        "bets": int(bets.sum()),
        "hits": int(hits.sum()),
        "cost": total,
        "back": int(back.sum()),
        "roi": roi,
        "margin": margin,
    }


def evaluate(races, odds_map, fit_model=fit_notifier):
    """オッズの記録がある日ごとに、その日より前のレースだけで学習し、通知ルールの買い目を精算する。

    日 → レースごとの (購入点数, 的中点数, 購入額, 払戻額) を返す。成績のないレースと、学習できるレースがない日は入らない。
    """
    by_day = {}
    for day in sorted({day for day, _, _ in odds_map}):
        train = [r for r in races if r.day < day]
        target = [r for r in races if r.day == day and (r.day, r.venue, r.no) in odds_map]
        if train and target:
            model = fit_model(train)
            by_day[day] = [settle_picks(r, race_picks(model, r, odds_map[r.day, r.venue, r.no])) for r in target]
    return by_day
