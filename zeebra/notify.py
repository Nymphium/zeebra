"""期待値候補を抽出し、Discord Webhook へ通知する。"""

import json
import urllib.request

from zeebra.ev import _odds_value, _ticket_key
from zeebra.tickets import TICKETS


def find_picks(probs_by_kind, odds, threshold=1.05, stake_yen=100, max_picks=3):
    """予測確率 * オッズ > threshold の買い目を期待値順に上限件数まで返す。"""
    picks = []
    for kind, probs in probs_by_kind.items():
        by_kind = odds.get(kind, {})
        for j, ticket in enumerate(TICKETS[kind]):
            key = _ticket_key(ticket)
            raw = by_kind.get(key)
            if raw is None:
                continue
            odd = _odds_value(raw)
            ev = float(probs[j]) * odd
            if ev > threshold:
                picks.append(
                    {
                        "kind": kind,
                        "ticket": key,
                        "yen": int(stake_yen),
                        "prob": float(probs[j]),
                        "odds": odd,
                        "ev": ev,
                    }
                )
    picks.sort(key=lambda p: -p["ev"])
    return picks[:max_picks]


def format_message(day, venue, no, picks, scheduled_deadline=None, page_deadline=None):
    """1レース分の買い目候補を Discord 向けテキストに整形する。"""
    deadline = page_deadline or (scheduled_deadline[11:16] if scheduled_deadline else "不明")
    lines = [f"[zeebra 検証用] {day} {int(venue):02d}場 {int(no)}R（締切 {deadline} / 展示・風波なし）"]
    for p in picks:
        lines.append(
            f"- {p['kind']} {p['ticket']}: {p['yen']}円（確率 {p['prob']:.1%} / オッズ {p['odds']:.2f} / EV {p['ev']:.2f}）"
        )
    return "\n".join(lines)


def send_discord(webhook_url, content, opener=urllib.request.urlopen):
    """Discord Webhook へ JSON メッセージを送る。URL 未設定なら送信しない。"""
    if not webhook_url:
        return False
    body = json.dumps({"content": content}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        webhook_url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        method="POST",
    )
    with opener(request, timeout=15):
        return True
