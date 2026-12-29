"""締切前に分かる情報から、1着確率と着順の決まり方を学習する(条件付きロジット)。"""

from dataclasses import dataclass

import numpy as np

from zeebra.tickets import order_probs

LANES = np.eye(6)
VENUES = np.eye(25)


def features(races):
    """レース×6艇×特徴量。艇番、選手とモーターの成績、年齢、今節成績、展示タイム、風と波、場ごとの1号艇の有利さ。"""
    racers = np.array([r.racers for r in races], float)
    times = np.array([r.exhibition for r in races], float)  # None は nan になる
    times = np.nan_to_num(times - np.nanmean(times, axis=1, keepdims=True))
    ages = np.array([r.ages if r.ages else (0,) * 6 for r in races], float)
    series = np.array([r.series if r.series else (None,) * 6 for r in races], float)
    counts = np.sum(~np.isnan(series), axis=1, keepdims=True)
    series_mean = np.divide(
        np.nansum(series, axis=1, keepdims=True), counts, out=np.zeros_like(counts, float), where=counts > 0
    )
    series = np.nan_to_num(series - series_mean)
    gap = racers[:, :, 1] - racers[:, :, 1].mean(axis=1, keepdims=True)
    lanes = np.broadcast_to(LANES, (len(races), 6, 6))
    inner = lanes[:, :, :1]
    wind, wave = (np.array([getattr(r, name) for r in races], float)[:, None, None] for name in ("wind", "wave"))
    venue = VENUES[[r.venue for r in races]][:, None, :]
    return np.concatenate(
        [
            lanes[:, :, 1:],
            racers,
            ages[:, :, None],
            series[:, :, None],
            times[:, :, None],
            inner * racers[:, :, :2],
            inner * np.tanh(gap[:, :, None] / 2),
            lanes[:, :, 1:] * wind,
            inner * wave,
            inner * venue,
        ],
        axis=2,
    )


def _softmax(score):
    e = np.exp(score - score.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _fit_stage(win, actual, excluded, l2=1.0):
    """残り艇から着順を選ぶ条件付きロジットで (指数, 艇番補正6要素) を求める。"""
    log_p = np.log(np.clip(win, 1e-12, 1.0))
    n = len(actual)
    rows = np.arange(n)
    active = np.ones((n, 6), float)
    for col in excluded:
        active[rows, col] = 0.0
    x = np.concatenate([log_p[:, :, None], np.broadcast_to(LANES[:, :5], (n, 6, 5))], axis=2)
    won = x[rows, actual].sum(0)
    w = np.zeros(6)
    w[0] = 0.6
    pen = np.diag([0.0, *([l2] * 5)])
    for _ in range(30):
        logits = (x @ w) - (1.0 - active) * 1e9
        p = _softmax(logits) * active
        p /= p.sum(1, keepdims=True)
        expected = np.einsum("ri,rik->rk", p, x)
        grad = expected.sum(0) - won + pen @ w
        hess = np.einsum("ri,rik,ril->kl", p, x, x, optimize=True) - expected.T @ expected + pen
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    lane = np.exp(np.append(w[1:], 0.0))
    return float(w[0]), lane / lane.mean()


@dataclass(frozen=True)
class Model:
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    second: float = 1.0
    third: float = 1.0
    lane2: np.ndarray | None = None
    lane3: np.ndarray | None = None

    def win(self, races):
        return _softmax((features(races) - self.mean) / self.scale @ self.weight)

    def orders(self, races):
        return order_probs(self.win(races), self.second, self.third, self.lane2, self.lane3)


def log_loss(p, hit):
    return -np.log(p[np.arange(len(hit)), hit]).mean()


def fit(races, l2):
    x = features(races)
    mean, scale = x.mean((0, 1)), x.std((0, 1))
    scale[scale < 1e-12] = 1  # 学習期間に開催のない場など、変化のない列
    x = (x - mean) / scale
    first = np.array([r.order[0] - 1 for r in races])
    second_hit = np.array([r.order[1] - 1 for r in races])
    third_hit = np.array([r.order[2] - 1 for r in races])
    won = x[np.arange(len(x)), first].sum(0)
    w = np.zeros(x.shape[2])
    for _ in range(50):  # ニュートン法。凸なので最適解は1つ
        p = _softmax(x @ w)
        expected = np.einsum("ri,rik->rk", p, x)
        grad = expected.sum(0) - won + l2 * w
        hess = np.einsum("ri,rik,ril->kl", p, x, x, optimize=True) - expected.T @ expected + l2 * np.eye(len(w))
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    else:
        raise RuntimeError("学習が収束しませんでした")

    win = _softmax(x @ w)
    second, lane2 = _fit_stage(win, second_hit, (first,))
    third, lane3 = _fit_stage(win, third_hit, (first, second_hit))
    return Model(mean, scale, w, second, third, lane2, lane3)
