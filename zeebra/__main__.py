"""python -m zeebra fetch 日数 / daily [評価日数] [取得日数] / backtest / ev / odds YYYYMMDD 場 レース / record [YYYYMMDD] [分前] / final YYYYMMDD / results YYYYMMDD / notify [on|off]"""

import os
import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

from zeebra import bets
from zeebra.daily import fetch_recent, format_cumulative, load_jsonl, update_daily_metrics
from zeebra.ev import evaluate, load_odds, summarize
from zeebra.model import fit, log_loss
from zeebra.notify import fit_notifier, notifier, notify_flag, send_discord, set_notify
from zeebra.odds import fetch_odds
from zeebra.predictions import save_prediction
from zeebra.races import _program, load
from zeebra.results import run_results
from zeebra.schedule import JST, load_program, parse_schedule, run_final, run_schedule
from zeebra.tickets import TICKETS, ticket_probs

DATA = Path("data")
# backtest の期間（YYMMDD、両端を含む）。データが増えても、選定に使った日が最終評価に混ざらないよう固定する。
# 最終評価より後はオッズを記録している期間なので、ev と daily で評価する。
TRAIN_END = "260802"
CHOOSE = ("260803", "261014")
FINAL = ("261015", "261226")
# 通知に使う5分前のほかにオッズを記録する時点（締切の何分前か）
SNAPSHOT_LEADS = (60, 15, 2)


def fetch(days):
    """昨日から遡って、手元にない日の番組表と成績を1件ずつ取る。"""
    return fetch_recent(days, DATA)


def daily(lookback_days=14, fetch_days=7):
    """直近の結果を取得し、日次の ML 精度・EV 検証キャッシュを更新する。"""
    fetch_result = fetch_recent(fetch_days, DATA)
    status = update_daily_metrics(DATA, lookback_days=lookback_days, fetch_result=fetch_result)
    print(
        f"daily done: result_days={status['total_result_days']} latest={status['latest_result_day']} "
        f"evaluated={status['evaluated_days']} updated={len(status['updated_days'])} "
        f"odds={status['odds_races']}R predictions={status['prediction_races']}R",
        flush=True,
    )
    _report_cumulative()
    return status


def _report_cumulative():
    """記録を始めた日からの累計を出力し、通知がオンなら Discord にも送る。"""
    metrics = DATA / "metrics"
    text = format_cumulative(load_jsonl(metrics / "daily.jsonl"), load_jsonl(metrics / "picks.jsonl"))
    if text is None:
        return
    print(text, flush=True)
    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "")
    if webhook and not notify_flag(DATA).exists():
        try:
            send_discord(webhook, text)
        except Exception as err:  # noqa: BLE001 - 通知の失敗で daily を失敗させない
            print(f"summary notify error: {type(err).__name__}: {' '.join(str(err).split())}", flush=True)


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
    train = [r for r in races if r.day <= TRAIN_END]
    choose = [r for r in races if CHOOSE[0] <= r.day <= CHOOSE[1]]
    final = [r for r in races if FINAL[0] <= r.day <= FINAL[1]]
    print(
        f"学習 {train[0].day}〜{TRAIN_END} {len(train)}レース / 選定 {'〜'.join(CHOOSE)} {len(choose)}レース"
        f" / 最終評価 {'〜'.join(FINAL)} {len(final)}レース"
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


def _make_on_odds(day, program_text, webhook, lead_minutes=5):
    """締切前オッズごとに予測を保存し、Webhook があれば買い目を通知する関数。"""
    try:
        train = [r for r in load(DATA) if r.day < day[2:]]
        if not train:
            raise ValueError(f"{day} より前の成績が {DATA}/ にありません")
        model = fit_notifier(train)
        train_end_day = max(r.day for r in train)
        train_races = len(train)
        send = (lambda text: send_discord(webhook, text)) if webhook else None

        def on_predict(r_day, venue, no, win, picks, scheduled_deadline, page_deadline, notified, *, captured_at=None):
            save_prediction(
                DATA / "predictions",
                r_day,
                venue,
                no,
                win,
                picks,
                train_end_day=train_end_day,
                train_races=train_races,
                captured_at=captured_at,
                scheduled_deadline=scheduled_deadline,
                page_deadline=page_deadline,
                notified=notified,
                lead_minutes=lead_minutes,
            )

        return notifier(
            model, _program(program_text), send, on_predict=on_predict, enabled=lambda: not notify_flag(DATA).exists()
        )
    except Exception as err:  # noqa: BLE001 - 予測用モデルの準備に失敗しても、取り直せない当日のオッズは記録する
        print(f"predict/notify disabled: {type(err).__name__}: {' '.join(str(err).split())}", flush=True)
        return None


def _record_results(day, stop):
    try:
        run_results(day, DATA / "predictions", DATA / "results", stop=stop, wait=stop.wait)
    except Exception as err:  # noqa: BLE001 - 結果の取得が落ちても、オッズの記録と通知を続ける
        print(f"results disabled: {type(err).__name__}: {' '.join(str(err).split())}", flush=True)


def record(day, lead_minutes=5):
    program_text = load_program(day, DATA)
    races = parse_schedule(program_text, day)
    on_odds = _make_on_odds(day, program_text, os.environ.get("DISCORD_WEBHOOK_URL", ""), lead_minutes=lead_minutes)
    # 1本の順番待ちでは取得が締切に間に合わないので、時点ごとにスレッドを分ける
    threads = [
        # daemon: 通知する記録が落ちたらプロセスごと終わらせ、systemd に再起動させる
        threading.Thread(
            target=run_schedule, args=(races, DATA / "odds" / f"lead{m}"), kwargs={"lead_minutes": m}, daemon=True
        )
        for m in SNAPSHOT_LEADS
        if m != lead_minutes
    ]
    stop = threading.Event()
    results = threading.Thread(target=_record_results, args=(day, stop), daemon=True)
    for thread in [*threads, results]:
        thread.start()
    run_schedule(races, DATA / "odds", lead_minutes=lead_minutes, on_odds=on_odds)
    for thread in threads:
        thread.join()
    # 締切前の取得を遅らせないように、全部終わってから確定オッズを取る
    run_final(races, DATA / "odds" / "final")
    stop.set()
    results.join()


def _run_cli(argv):
    match argv:
        case ["fetch", days]:
            fetch(int(days))
        case ["daily", *rest] if len(rest) <= 2:
            status = daily(*map(int, rest))
            if (status.get("fetch") or {}).get("errors"):
                sys.exit(1)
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
        case ["final", day]:
            run_final(parse_schedule(load_program(day, DATA), day), DATA / "odds" / "final")
        case ["results", day]:
            run_results(day, DATA / "predictions", DATA / "results", once=True, give_up_minutes=None)
        case ["notify", *rest] if rest in ([], ["on"], ["off"]):
            if rest:
                set_notify(DATA, rest == ["on"])
            print("notify off" if notify_flag(DATA).exists() else "notify on")
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    _run_cli(sys.argv[1:])
