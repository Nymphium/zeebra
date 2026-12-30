"""通知ルールで買い目を選び、Discord Webhook へ通知する。

通知ルール: 2連単・2連複のうち、締切前モデルの的中確率が30%以上で、確率 × 締切前オッズ > 1.5 の買い目から、
確率のいちばん高い1点だけ（1レース1点）。賭け金は、確定オッズが締切前の0.7倍に下がっても
的中の利益が 1,000 円以上になる最小額（100円単位）。
"""

import json
import math
import urllib.request
from datetime import datetime
from pathlib import Path

from zeebra.model import fit
from zeebra.races import Race
from zeebra.schedule import JST
from zeebra.tickets import TICKETS, ticket_probs

KINDS = ("単勝", "複勝", "2連単", "2連複")  # 記録・集計する券種（変えない）
# 通知する券種。締切5分前の単勝・複勝は票が少なく、確定までにオッズが大きく変わるので通知しない
NOTIFY_KINDS = ("2連単", "2連複")
MIN_PROB = 0.30  # 通知する買い目の的中確率の下限。当たりやすい買い目だけにする
MIN_EV = 1.5  # 通知する買い目の「確率 × 締切前オッズ」がこの値より大きいこと
TARGET_PROFIT = 1000  # 的中したときの利益の目標（円）
# 確定オッズ ÷ 締切5分前のオッズ の見込み。2026-12-30 に的中した6点の平均が 0.72。確定オッズの記録がたまったら見積もり直す
FINAL_ODDS_RATIO = 0.7
MAX_PICKS = 1  # 1レースに通知する点数。2点以上買うと、外れた分の賭け金で的中の利益が目標を下回る
# 通知ルールの数値。daily は、これが変わった日を今のルールで評価し直す
RULE = {
    "kinds": list(NOTIFY_KINDS),
    "min_prob": MIN_PROB,
    "min_ev": MIN_EV,
    "max_picks": MAX_PICKS,
    "target_profit": TARGET_PROFIT,
    "final_odds_ratio": FINAL_ODDS_RATIO,
}


def _ticket_key(ticket):
    return "-".join(map(str, ticket))


def _odds_value(raw):
    # 複勝は [下限, 上限] なので保守的に下限を使う
    return float(raw[0]) if isinstance(raw, list) else float(raw)


def target_stake(odds, profit=TARGET_PROFIT, ratio=FINAL_ODDS_RATIO):
    """的中したときの利益が profit 円以上になる最小の賭け金（100円単位）。届かないオッズなら None。

    確定オッズは締切前のオッズの ratio 倍まで下がると見込む。
    """
    gain = odds * ratio - 1  # 賭け金1円あたりの利益の見込み
    if gain <= 0:
        return None
    # round は浮動小数の誤差で100円多くならないようにするため
    return math.ceil(round(profit / gain, 6) / 100) * 100


def find_picks(probs_by_kind, odds, threshold=MIN_EV, max_picks=MAX_PICKS, min_prob=MIN_PROB):
    """的中確率が min_prob 以上で、確率 * オッズ > threshold の買い目を、確率の高い順（同じなら期待値順）に上限件数まで返す。

    賭け金は target_stake で決め、目標の利益に届かないオッズの買い目は含めない。
    """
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
            yen = target_stake(odd)
            if probs[j] >= min_prob and ev > threshold and yen is not None:
                picks.append(
                    {
                        "kind": kind,
                        "ticket": key,
                        "yen": yen,
                        "prob": float(probs[j]),
                        "odds": odd,
                        "ev": ev,
                    }
                )
    picks.sort(key=lambda p: (-p["prob"], -p["ev"]))
    return picks[:max_picks]


def notify_flag(data):
    """このファイルがあるあいだは通知を送らない。ファイルで持つのは、動いている record を止めずに切り替えるため。"""
    return Path(data) / "notify_off"


def set_notify(data, on):
    """通知をオン（on が真）かオフにする。すでにその状態でもエラーにしない。"""
    flag = notify_flag(data)
    if on:
        flag.unlink(missing_ok=True)
    else:
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.touch()


def fit_notifier(train):
    """通知ルールが使う締切前モデルを、train（対象日より前のレース）で学習する。"""
    return fit(train, 100, blind=True)


def race_picks(model, race, odds):
    """通知ルールで選んだ1レース分の買い目。通知と ev の検証が同じ買い目になるよう、どちらもこれを使う。"""
    orders = model.orders([race])
    return find_picks({kind: ticket_probs(orders, kind)[0] for kind in NOTIFY_KINDS}, odds)


def notifier(model, entries, send, on_predict=None, enabled=lambda: True):
    """締切前オッズを受け取り、通知ルールの買い目があれば send(本文) へ渡す関数を返す。

    entries は番組表の (場, レース) → 艇番 → (成績, 年齢, 今節成績)。6艇そろわないレースは通知しない。
    on_predict が指定された場合は、買い目がなくても・送信に失敗しても予測結果を渡す。
    enabled() は送る直前に毎回呼び、偽なら送らず未通知として扱う。
    送信の失敗などの例外は呼び出し側（run_schedule）へ伝える。
    """

    def on_odds(day, venue, no, odds, scheduled_deadline, page_deadline):
        info = entries.get((venue, no), {})
        if len(info) != 6:
            return
        racers, ages, series = zip(*(info[b] for b in range(1, 7)))
        race = Race(day[2:], venue, no, racers, (None,) * 6, 0, 0, (), frozenset(), {}, ages, series)
        win = model.win([race])[0] if on_predict is not None else None
        picks = race_picks(model, race, odds)
        captured_at = datetime.now(JST).isoformat(timespec="seconds") if on_predict is not None else None
        notified = False
        try:
            if send is not None and picks and enabled():
                send(format_message(day, venue, no, picks, scheduled_deadline, page_deadline))
                notified = True
        finally:
            if on_predict is not None:
                on_predict(
                    day,
                    venue,
                    no,
                    win,
                    picks,
                    scheduled_deadline,
                    page_deadline,
                    notified,
                    captured_at=captured_at,
                )

    return on_odds


def format_message(day, venue, no, picks, scheduled_deadline=None, page_deadline=None):
    """1レース分の買い目候補を Discord 向けテキストに整形する。"""
    deadline = page_deadline or (scheduled_deadline[11:16] if scheduled_deadline else "不明")
    lines = [f"[zeebra] {day} {int(venue):02d}場 {int(no)}R（締切 {deadline} / 展示・風波なし）"]
    for p in picks:
        profit = round(p["yen"] * p["odds"] * FINAL_ODDS_RATIO) - p["yen"]
        lines.append(
            f"- {p['kind']} {p['ticket']}: {p['yen']:,}円（確率 {p['prob']:.1%} / オッズ {p['odds']:.2f} / "
            f"EV {p['ev']:.2f} / 的中で +{profit:,}円見込み）"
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
