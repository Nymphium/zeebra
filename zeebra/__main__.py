"""python -m zeebra fetch 日数 / backtest / ev / odds YYYYMMDD 場 レース / record [YYYYMMDD] [分前]"""

import os
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from zeebra import bets
from zeebra.ev import evaluate_ev, load_odds
from zeebra.model import fit, log_loss
from zeebra.notify import find_picks, format_message, send_discord
from zeebra.odds import fetch_odds
from zeebra.races import Race, _program, load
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
    races = load(DATA)
    odds_days = {day for day, _, _ in odds_map}
    cutoff = min(odds_days)
    train = [r for r in races if r.day < cutoff]
    target = [r for r in races if (r.day, r.venue, r.no) in odds_map]
    if not train or not target:
        sys.exit(f"突合できるデータが不足しています（学習 {len(train)}R / 対象 {len(target)}R）。")
    model = fit(train, 100)
    orders = model.orders(target)
    print(f"学習 {len(train)}レース / 評価（オッズ突合済み） {len(target)}レース")
    print("\n| 券種 | 閾値 | 購入点数 | 的中R | 回収率 |\n|---|---|---|---|---|")
    for kind in ("単勝", "複勝", "2連単", "2連複"):
        probs = ticket_probs(orders, kind)
        for threshold in (0.95, 1.0, 1.05, 1.1, 1.2):
            r = evaluate_ev(target, probs, kind, odds_map, threshold)
            if r["bets"]:
                print(f"| {kind} | {threshold:.2f} | {r['bets']} | {r['hits']} | {r['roi']:.1%} ±{r['margin']:.1%} |")


def record(day, lead_minutes=5):
    program_text = load_program(day, DATA)
    races = parse_schedule(program_text, day)
    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "")
    fetcher = fetch_odds
    if webhook:
        entries = _program(program_text)
        cutoff = day[2:] if len(day) == 8 else day
        train = [r for r in load(DATA) if r.day < cutoff]
        if train:
            model = fit(train, 100)

            def on_odds(r_day, venue, no, odds, scheduled_deadline, page_deadline):
                info = entries.get((venue, no), {})
                if len(info) != 6:
                    return
                race = Race(
                    r_day[2:],
                    venue,
                    no,
                    tuple(info[b][0] for b in range(1, 7)),
                    (None,) * 6,
                    0,
                    0,
                    (),
                    frozenset(),
                    {},
                    tuple(info[b][1] for b in range(1, 7)),
                    tuple(info[b][2] for b in range(1, 7)),
                )
                orders = model.orders([race])
                probs_by_kind = {k: ticket_probs(orders, k)[0] for k in ("単勝", "複勝", "2連単", "2連複")}
                picks = find_picks(probs_by_kind, odds)
                if picks:
                    send_discord(webhook, format_message(r_day, venue, no, picks, scheduled_deadline, page_deadline))

            def fetcher(r_day, venue, no, out_dir, scheduled_deadline=None):
                return fetch_odds(
                    r_day, venue, no, out_dir=out_dir, scheduled_deadline=scheduled_deadline, on_odds=on_odds
                )

    run_schedule(races, DATA / "odds", lead_minutes=lead_minutes, fetch=fetcher)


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
