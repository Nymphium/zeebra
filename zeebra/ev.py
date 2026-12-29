"""締切前オッズと予測確率・公式結果を使って、期待値ベースの回収率を検証する。"""

import json
from pathlib import Path

import numpy as np

from zeebra import bets
from zeebra.tickets import TICKETS


def _ticket_key(ticket):
    return "-".join(map(str, ticket))


def _odds_value(raw):
    # 複勝は [下限, 上限] なので保守的に下限を使う
    return float(raw[0]) if isinstance(raw, list) else float(raw)


def load_odds(directory):
    """directory 配下の *.jsonl から (day(YYMMDD), venue, no) → odds 辞書を読む。同一レースは後勝ち。"""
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
                    day = row["day"][2:] if len(row["day"]) == 8 else row["day"]
                    out[(day, int(row["venue"]), int(row["no"]))] = row["odds"]
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
    return out


def evaluate_ev(races, probs, kind, odds_map, threshold):
    """予測確率 * 締切前オッズ > threshold の組を1口ずつ買った場合の成績を返す。"""
    tickets = TICKETS[kind]
    stakes = np.zeros((len(races), len(tickets)), dtype=int)
    for i, race in enumerate(races):
        by_kind = odds_map.get((race.day, race.venue, race.no), {}).get(kind, {})
        if not by_kind:
            continue
        for j, ticket in enumerate(tickets):
            raw = by_kind.get(_ticket_key(ticket))
            if raw is None:
                continue
            if probs[i, j] * _odds_value(raw) > threshold:
                stakes[i, j] = 1
    cost, back = bets.settle(races, kind, stakes)
    total_cost = int(cost.sum())
    total_back = int(back.sum())
    total_bets = int(stakes.sum())
    roi = total_back / total_cost if total_cost else 0.0
    margin = 1.96 * float(np.sqrt(((back - roi * cost) ** 2).sum())) / total_cost if total_cost else 0.0
    return {
        "bets": total_bets,
        "hits": int((back > 0).sum()),
        "cost": total_cost,
        "back": total_back,
        "roi": roi,
        "margin": margin,
    }
