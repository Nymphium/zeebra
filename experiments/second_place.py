"""2着を「1着が誰か」で条件づけて学習し直し、2連単・2連複の対数損失を今のモデルと確定オッズに比べる。

python -m experiments.second_place data
"""

import json
import sys
from math import log
from pathlib import Path

import numpy as np

from zeebra import bets
from zeebra.__main__ import CHOOSE, FINAL, TRAIN_END
from zeebra.daily import fit_full
from zeebra.ev import summarize
from zeebra.model import LANES, _blind, features
from zeebra.notify import fit_notifier
from zeebra.races import load
from zeebra.tickets import TICKETS, ticket_probs

KINDS = ("2連単", "2連複")
STAGES = ("S0", "S1", "S2", "S3")
L2 = (1, 10, 100, 1000)
# PAIRS[i, j] は「1着 i、2着 j」の30通りのダミー
PAIRS = np.zeros((6, 6, 30))
PAIRS[~np.eye(6, dtype=bool)] = np.eye(30)


def design(stage, win, x, winner):
    """レース×6艇×特徴量。winner は各レースの1着とする艇(0始まり)。段階ごとに右へ列を足す。"""
    n = len(win)
    log_p = np.log(np.clip(win, 1e-12, 1.0))[:, :, None]
    blocks = [log_p, np.broadcast_to(LANES[:, :5], (n, 6, 5))]
    if stage >= 1:
        blocks.append(PAIRS[winner])
    if stage >= 2:
        blocks.append(LANES[winner][:, None, :] * log_p)
    if stage >= 3:
        blocks.append(x)
    return np.concatenate(blocks, axis=2)


def _probs(z, w, winner):
    score = z @ w
    score[np.arange(len(z)), winner] = -np.inf
    e = np.exp(score - score.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_second(stage, win, x, first, second, l2):
    """実際の1着を条件に、実際の2着を選ぶ条件付きロジットの重み。log P の係数には正則化を掛けない。"""
    z = design(stage, win, x, first)
    k = z.shape[2]
    flat = z.reshape(-1, k)
    won = z[np.arange(len(z)), second].sum(0)
    pen = np.diag([0.0, *([l2] * (k - 1))])
    w = np.zeros(k)
    w[0] = 0.6
    for _ in range(50):
        p = _probs(z, w, first)
        expected = np.einsum("ri,rik->rk", p, z)
        grad = expected.sum(0) - won + pen @ w
        hess = (z * p[:, :, None]).reshape(-1, k).T @ flat - expected.T @ expected + pen
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            return w
    raise RuntimeError(f"S{stage} l2={l2} の学習が収束しませんでした")


def conditional(w, stage, win, x):
    """P(j が2着 | i が1着)。レース×i×j。"""
    winners = (np.full(len(win), i) for i in range(6))
    return np.stack([_probs(design(stage, win, x, i), w, i) for i in winners], axis=1)


def pair_probs(win, cond):
    """券種 → レース×組の確率(組は TICKETS の順)。"""
    i, j = np.array(TICKETS["2連単"]).T - 1
    exacta = win[:, i] * cond[:, i, j]
    index = {t: n for n, t in enumerate(TICKETS["2連単"])}
    quinella = np.stack([exacta[:, index[a, b]] + exacta[:, index[b, a]] for a, b in TICKETS["2連複"]], axis=1)
    return {"2連単": exacta, "2連複": quinella}


def market_loss(payout, constant):
    """当たった組の払戻(100円あたり)から求める、市場の対数損失。"""
    return -log(min(1.0, 100 / payout / constant))


def market_constants(path):
    """券種 → (全組の 1/オッズ の合計のレース平均, レース数)。全組のオッズがそろうレースだけ使う。"""
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["venue"], row["no"]] = row["odds"]
    out = {}
    for kind in KINDS:
        sums = [
            sum(1 / v for v in odds[kind].values())
            for odds in rows.values()
            if len(odds.get(kind, {})) == len(TICKETS[kind]) and all(odds[kind].values())
        ]
        out[kind] = float(np.mean(sums)), len(sums)
    return out


class Period:
    """学習するレースと評価するレース。1着モデルは学習するレースだけで学習する。"""

    def __init__(self, train, test, full):
        model = (fit_full if full else fit_notifier)(train)
        self.model, self.train, self.test = model, self._inputs(model, train, full), self._inputs(model, test, full)
        self.races = test

    @staticmethod
    def _inputs(model, races, full):
        seen = races if full else _blind(races)
        x = (features(seen) - model.mean) / model.scale
        first, second = (np.array([r.order[k] - 1 for r in races]) for k in (0, 1))
        return model.win(seen), x, first, second

    def second_stage(self, stage, l2):
        w = fit_second(stage, *self.train, l2)
        win, x, _, _ = self.test
        return w, conditional(w, stage, win, x)

    def second_loss(self, cond):
        """レースごとの −log P(実際の2着 | 実際の1着)。"""
        _, _, first, second = self.test
        return -np.log(cond[np.arange(len(first)), first, second])

    def evaluate(self, cond):
        """券種 → (レースごとの対数損失, 本命1点の精算結果, 返還艇を含む買い目を返還した精算結果)。"""
        out = {}
        for kind, p in pair_probs(self.test[0], cond).items():
            tickets = TICKETS[kind]
            index = {t: n for n, t in enumerate(tickets)}
            hit = [index[next(iter(r.payouts[kind]))] for r in self.races]
            back = [r.payouts[kind].get(tickets[n], 0) for r, n in zip(self.races, p.argmax(1))]
            roi = summarize([(1, b > 0, 100, b) for b in back])
            cost, returned = bets.settle(self.races, kind, bets.top(p, 1))
            refunded = summarize([(1, 0, c, b) for c, b in zip(cost, returned)])
            out[kind] = -np.log(p[np.arange(len(hit)), hit]), roi, refunded
        return out

    def current(self):
        """今のモデルの P(j | i)。"""
        orders = self.model.orders(self.races)  # 締切前モデルは伏せた列の重みが0なので、そのまま渡せる
        exacta = ticket_probs(orders, "2連単")
        cond = np.zeros((len(self.races), 6, 6))
        for n, (i, j) in enumerate(TICKETS["2連単"]):
            cond[:, i - 1, j - 1] = exacta[:, n] / self.test[0][:, i - 1]
        return cond


def diff(a, b):
    """同じレースごとの差の平均と95%の幅。"""
    d = a - b
    return f"{d.mean():+.4f} ±{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.4f}"


def main(data):
    races = load(data)
    train = [r for r in races if r.day <= TRAIN_END]
    choose = [r for r in races if CHOOSE[0] <= r.day <= CHOOSE[1]]
    final = [r for r in races if FINAL[0] <= r.day <= FINAL[1]]
    print(f"レース数: 学習 {len(train)} / 選定 {len(choose)} / 最終評価 {len(final)}\n")

    constants = market_constants(Path(data) / "odds" / "final" / "20261230.jsonl")
    market = {}
    for kind in KINDS:
        constant, n = constants[kind]
        market[kind] = np.array([market_loss(next(iter(r.payouts[kind].values())), constant) for r in final])
        print(f"市場 {kind}: 定数 {constant:.3f} ({n}レース) 対数損失 {market[kind].mean():.4f}")

    selecting, last = Period(train, choose, False), Period(train + choose, final, False)
    win, _, first, _ = last.test
    print(f"今のモデル 1着の対数損失 {-np.log(win[np.arange(len(first)), first]).mean():.4f}")
    base_cond = last.current()
    base = last.evaluate(base_cond)

    header = ["モデル", "l2", "2着 選定", "2着 最終"]
    for kind in KINDS:
        header += [
            f"{kind} 対数損失",
            f"{kind} 今との差",
            f"{kind} 市場との差",
            f"{kind} 本命回収率",
            f"{kind} 返還込み",
        ]
    print("\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))

    def row(name, l2, chosen, period, cond):
        cells = [name, str(l2), chosen, f"{period.second_loss(cond).mean():.4f}"]
        for kind, (loss, *rois) in period.evaluate(cond).items():
            cells += [f"{loss.mean():.4f}", diff(loss, base[kind][0]), diff(loss, market[kind])]
            cells += [f"{r['roi']:.2%} ±{r['margin']:.2%}" for r in rois]
        print("| " + " | ".join(cells) + " |", flush=True)

    def choose_l2(period, stage):
        losses = {
            l2: period.second_loss(period.second_stage(stage, l2)[1]).mean() for l2 in ((1,) if not stage else L2)
        }
        print(
            f"S{stage} 選定期間の2着の対数損失 { ({k: round(float(v), 5) for k, v in losses.items()}) }",
            file=sys.stderr,
        )
        best = min(losses, key=losses.get)
        return best, float(losses[best])

    row("今のモデル", 1, f"{selecting.second_loss(selecting.current()).mean():.4f}", last, base_cond)
    chosen, weights = {}, {}
    for stage, name in enumerate(STAGES):
        l2, loss = choose_l2(selecting, stage)
        weights[stage], cond = last.second_stage(stage, l2)
        chosen[stage] = loss
        row(name, l2, f"{loss:.4f}", last, cond)

    best = min(chosen, key=chosen.get)
    selecting_full, last_full = Period(train, choose, True), Period(train + choose, final, True)
    row(
        "今の形+展示・風波",
        1,
        f"{selecting_full.second_loss(selecting_full.current()).mean():.4f}",
        last_full,
        last_full.current(),
    )
    l2, loss = choose_l2(selecting_full, best)
    row(f"{STAGES[best]}+展示・風波", l2, f"{loss:.4f}", last_full, last_full.second_stage(best, l2)[1])

    # S1 の艇番の効き: 艇番補正 + 1着×2着 の指数を、1着ごとに残り5艇の平均で割る
    w = weights[1]
    effect = np.exp(np.append(w[1:6], 0.0) + PAIRS @ w[6:36])
    np.fill_diagonal(effect, 0)
    effect /= effect.sum(1, keepdims=True) / 5
    _, _, first, second = last.train
    count = np.zeros((6, 6))
    np.add.at(count, (first, second), 1)
    for title, table in (
        ("S1 の2着の艇番の倍率(平均1)", effect),
        ("学習+選定の実際の2着の割合", count / count.sum(1, keepdims=True)),
    ):
        print(f"\n{title}\n\n| 1着＼2着 | 1 | 2 | 3 | 4 | 5 | 6 |\n|" + "---|" * 7)
        for i, values in enumerate(table):
            print(f"| {i + 1} | " + " | ".join("-" if i == j else f"{v:.2f}" for j, v in enumerate(values)) + " |")
    print(f"\nlog P の係数(S0, S1): {weights[0][0]:.3f}, {w[0]:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
