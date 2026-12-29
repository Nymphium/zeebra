"""python -m zeebra fetch 日数 / backtest / ev / odds YYYYMMDD 場 レース / record [YYYYMMDD] [分前]"""

import os
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from zeebra import bets
from zeebra.ev import evaluate, load_odds, summarize
from zeebra.model import fit, log_loss
from zeebra.notify import fit_notifier, notifier, send_discord
from zeebra.odds import fetch_odds
from zeebra.races import _program, load
from zeebra.schedule import JST, load_program, parse_schedule, run_schedule
from zeebra.tickets import TICKETS, ticket_probs

DATA = Path("data")


def fetch(days):
    """昨日から遡って、手元にない日の番組表と成績を1件ずつ取る。"""
    DATA.mkdir(exist_ok=True)
    for back in range(1, days + 1):
        day = date.today() - timedelta(days=back)
        for kind in "KB":
            path = DATA / f"{kind.lower()}{day:%y%m%d}.lzh"
            if path.exists():
                continue
            url = f"https://www1.mbrace.or.jp/od2/{kind}/{day:%Y%m}/{path.name}"
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
            print(path.name, flush=True)
            time.sleep(1)


def plans(model, races):
    """比べる買い方。名前 → (券種, 口数の行列)"""
    win, orders = model.win(races), model.orders(races)
    lane1 = np.zeros((len(races), 6), int)
    lane1[:, 0] = 1
    out = {f"{kind} いつも1号艇": (kind, lane1) for kind in ("単勝", "複勝")}
    for kind in TICKETS:
        p = ticket_probs(orders, kind)
        # 複勝と拡連複は1レースに複数当たり、確率の合計が1を超えるので、1にそろえてから広げる
        wide = bets.cover(p / p.sum(1, keepdims=True), 0.5)
        out[f"{kind} 上位1点"] = kind, bets.top(p, 1)
        out[f"{kind} 上位3点"] = kind, bets.top(p, 3)
        out[f"{kind} 確率5割まで均等"] = kind, wide
        out[f"{kind} 確率5割まで比例配分"] = kind, bets.weighted(p, wide, 50)
        if kind in ("2連単", "3連単"):
            out[f"{kind} 上位3艇ボックス"] = kind, bets.box(win, kind, 3)
            out[f"{kind} 本命から3艇へ流し"] = kind, bets.flow(win, kind, 3)
    return out


def score(races, kind, stakes):
    """回収率、その95%幅、的中率、最長連敗、平均点数。"""
    cost, back = bets.settle(races, kind, stakes)
    rate = back.sum() / cost.sum()
    margin = 1.96 * np.sqrt(((back - rate * cost) ** 2).sum()) / cost.sum()
    streak = longest = 0
    for hit in back > 0:
        streak = 0 if hit else streak + 1
        longest = max(longest, streak)
    return rate, margin, (back > 0).mean(), longest, (stakes > 0).sum(1).mean()


def backtest():
    races = load(DATA)
    days = sorted({r.day for r in races})
    a, b = days[len(days) * 6 // 10], days[len(days) * 8 // 10]
    train = [r for r in races if r.day < a]
    choose = [r for r in races if a <= r.day < b]
    final = [r for r in races if r.day >= b]
    print(
        f"学習 {days[0]}〜 {len(train)}レース / 選定 {a}〜 {len(choose)}レース / 最終評価 {b}〜{days[-1]} {len(final)}レース"
    )

    first = lambda rs: np.array([r.order[0] - 1 for r in rs])
    losses = {l2: log_loss(fit(train, l2).win(choose), first(choose)) for l2 in (1, 10, 100, 1000)}
    l2 = min(losses, key=losses.get)
    model, last = fit(train, l2), fit(train + choose, l2)

    win, hit = last.win(final), first(final)
    lane = np.bincount(first(train + choose), minlength=6) / len(train + choose)
    print(
        f"\n1着予測（最終評価）: 的中率 {np.mean(win.argmax(1) == hit):.1%}（いつも1号艇 {np.mean(hit == 0):.1%}）",
        end=" ",
    )
    print(f"対数損失 {log_loss(win, hit):.4f}（艇番の平均だけ {-np.log(lane[hit]).mean():.4f}）")
    print(f"正則化 {l2} / 強さの効き 2着 {last.second:.2f} 乗, 3着 {last.third:.2f} 乗")
    best = win.max(1)
    for lo, hi in ((0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
        m = (best >= lo) & (best < hi)
        if m.any():
            print(
                f"  本命の予測 {best[m].mean():.1%} → 実際 {np.mean(win[m].argmax(1) == hit[m]):.1%}（{m.sum()}レース）"
            )

    before = {name: score(choose, *plan) for name, plan in plans(model, choose).items()}
    after = {name: score(final, *plan) for name, plan in plans(last, final).items()}
    print(
        "\n| 買い方（選定期間の回収率順） | 点数 | 的中率 | 最長連敗 | 回収率 選定 | 回収率 最終評価 |\n|---|---|---|---|---|---|"
    )
    for name in sorted(before, key=lambda n: -before[n][0]):
        rate, margin, hits, streak, points = after[name]
        print(
            f"| {name} | {points:.1f} | {hits:.1%} | {streak} | {before[name][0]:.1%} ±{before[name][1]:.1%} ", end=""
        )
        print(f"| {rate:.1%} ±{margin:.1%} |")


def ev_backtest():
    odds_map = load_odds(DATA / "odds")
    if not odds_map:
        sys.exit("data/odds/ にオッズ記録がありません。先に record で記録してください。")
    by_day = evaluate(load(DATA), odds_map)
    settled = sum(map(len, by_day.values()))
    if not settled:
        sys.exit(
            f"オッズ記録 {len(odds_map)}レースに、成績と突き合わせられるレースがありません。fetch で成績を取得してください。"
        )
    print(f"通知ルールの買い目を精算（オッズ記録 {len(odds_map)}レース中、成績のある {settled}レース）")
    print("\n| 日 | 購入点数 | 的中点数 | 購入額 | 払戻額 | 回収率 |\n|---|---|---|---|---|---|")
    total = [row for rows in by_day.values() for row in rows]
    for name, rows in [*by_day.items(), ("合計", total)]:
        r = summarize(rows)
        roi = f"{r['roi']:.1%} ±{r['margin']:.1%}" if r["cost"] else "-"
        print(f"| {name} | {r['bets']} | {r['hits']} | {r['cost']} | {r['back']} | {roi} |")


def _make_on_odds(day, program_text, webhook):
    """締切前オッズごとに買い目を通知する関数。Webhook が未設定か、通知用モデルを準備できなければ None。"""
    if not webhook:
        return None
    try:
        train = [r for r in load(DATA) if r.day < day[2:]]
        if not train:
            raise ValueError(f"{day} より前の成績が {DATA}/ にありません")
        return notifier(fit_notifier(train), _program(program_text), lambda text: send_discord(webhook, text))
    except Exception as err:  # noqa: BLE001 - 通知用モデルの準備に失敗しても、取り直せない当日のオッズは記録する
        print(f"notify disabled: {type(err).__name__}: {' '.join(str(err).split())}", flush=True)
        return None


def record(day, lead_minutes=5):
    program_text = load_program(day, DATA)
    races = parse_schedule(program_text, day)
    on_odds = _make_on_odds(day, program_text, os.environ.get("DISCORD_WEBHOOK_URL", ""))
    run_schedule(races, DATA / "odds", lead_minutes=lead_minutes, on_odds=on_odds)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["fetch", days]:
            fetch(int(days))
        case ["backtest"]:
            backtest()
        case ["ev"]:
            ev_backtest()
        case ["odds", day, venue, no]:
            print(fetch_odds(day, int(venue), int(no)))
        case ["record"]:
            record(datetime.now(JST).strftime("%Y%m%d"))
        case ["record", day]:
            record(day)
        case ["record", day, lead]:
            record(day, int(lead))
        case _:
            sys.exit(__doc__)
