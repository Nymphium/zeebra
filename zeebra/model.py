"""締切前に分かる情報から、1着確率と着順の決まり方を学習する(条件付きロジット)。"""

from dataclasses import dataclass

import numpy as np

from zeebra.tickets import ORDERS, order_probs

LANES = np.eye(6)
VENUES = np.eye(25)
_ORDER_INDEX = {o: i for i, o in enumerate(ORDERS)}


def features(races):
    """レース×6艇×特徴量。艇番、選手とモーターの成績、展示タイム、風と波、場ごとの1号艇の有利さ。"""
    racers = np.array([r.racers for r in races], float)
    times = np.array([r.exhibition for r in races], float)  # None は nan になる
    times = np.nan_to_num(times - np.nanmean(times, axis=1, keepdims=True))
    gap = racers[:, :, 1] - racers[:, :, 1].mean(axis=1, keepdims=True)
    lanes = np.broadcast_to(LANES, (len(races), 6, 6))
    inner = lanes[:, :, :1]
    wind, wave = (np.array([getattr(r, name) for r in races], float)[:, None, None] for name in ("wind", "wave"))
    venue = VENUES[[r.venue for r in races]][:, None, :]
    return np.concatenate(
        [lanes[:, :, 1:], racers, times[:, :, None], inner * racers[:, :, :2], inner * np.tanh(gap[:, :, None] / 2)]
        + [lanes[:, :, 1:] * wind, inner * wave, inner * venue],
        axis=2,
    )


def _softmax(score):
    e = np.exp(score - score.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@dataclass(frozen=True)
class Model:
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    second: float = 1.0
    third: float = 1.0

    def win(self, races):
        return _softmax((features(races) - self.mean) / self.scale @ self.weight)

    def orders(self, races):
        return order_probs(self.win(races), self.second, self.third)


def log_loss(p, hit):
    return -np.log(p[np.arange(len(hit)), hit]).mean()


def fit(races, l2):
    x = features(races)
    mean, scale = x.mean((0, 1)), x.std((0, 1))
    scale[scale < 1e-12] = 1  # 学習期間に開催のない場など、変化のない列
    x = (x - mean) / scale
    first = np.array([r.order[0] - 1 for r in races])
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
    actual = np.array([_ORDER_INDEX[r.order] for r in races])
    grid = np.arange(0, 1.51, 0.02)
    # 対数尤度は2着の項と3着の項の和なので、別々に選んでよい
    second = min(grid, key=lambda s: log_loss(order_probs(win, s, 1.0), actual))
    third = min(grid, key=lambda t: log_loss(order_probs(win, 1.0, t), actual))
    return Model(mean, scale, w, float(second), float(third))
