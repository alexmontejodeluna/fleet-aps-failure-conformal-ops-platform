"""Metrics, Platt scaling & PAVA isotonic calibration."""

from __future__ import annotations

import numpy as np


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def roc_auc_score(y_true: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    sc = np.asarray(s, dtype=np.float64)
    np_, nn = int(y.sum()), len(y) - int(y.sum())
    if np_ == 0 or nn == 0:
        return 0.5
    order = np.argsort(sc, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ss = sc[order]
    i, n = 0, len(sc)
    while i < n:
        j = i
        while j + 1 < n and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn))


def pr_auc_score(y_true: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    np_ = int(y.sum())
    if np_ == 0:
        return 0.0
    ys = y[np.argsort(-np.asarray(s, dtype=np.float64), kind="mergesort")]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / np_)


def brier_score(y_true: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.clip(p, 0.0, 1.0) - y_true) ** 2))


def ece_score(y_true: np.ndarray, p: np.ndarray, n_bins: int = 12) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    pc = np.clip(p, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for k in range(n_bins):
        m = (pc >= edges[k]) & (pc <= edges[k + 1] if k == n_bins - 1 else pc < edges[k + 1])
        c = int(m.sum())
        if c:
            ece += (c / n) * abs(float(y[m].mean()) - float(pc[m].mean()))
    return float(ece)


def binary_metrics(y_true: np.ndarray, p: np.ndarray, threshold: float = 0.0196) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int32)
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred = (pc >= threshold).astype(np.int32)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2.0 * prec * tpr / max(prec + tpr, 1e-12)
    return {
        "roc_auc": round(roc_auc_score(y, pc), 4),
        "pr_auc": round(pr_auc_score(y, pc), 4),
        "brier": round(brier_score(y, pc), 4),
        "ece": round(ece_score(y, pc), 4),
        "tpr": round(float(tpr), 4),
        "fpr": round(float(fpr), 4),
        "precision": round(float(prec), 4),
        "f1": round(float(f1), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def reliability_bins(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    y = np.asarray(y_true, dtype=np.float64)
    pc = np.clip(p, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for k in range(n_bins):
        m = (pc >= edges[k]) & (pc <= edges[k + 1] if k == n_bins - 1 else pc < edges[k + 1])
        c = int(m.sum())
        if c >= 5:
            out.append({"mean_pred": round(float(pc[m].mean()), 4), "empirical_rate": round(float(y[m].mean()), 4), "count": c})
    return out


class PlattCalibrator:
    def __init__(self) -> None:
        self.a_, self.b_ = 1.0, 0.0

    def _loss(self, z: np.ndarray, y: np.ndarray, a: float, b: float) -> float:
        s = np.clip(a * z + b, -35.0, 35.0)
        return float(np.sum(np.logaddexp(0.0, s) - y * s)) + 1e-2 * (a - 1.0) ** 2 + 1e-2 * b * b

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "PlattCalibrator":
        z = _logit(np.asarray(p_cal, dtype=np.float64))
        y = np.asarray(y_cal, dtype=np.float64)
        a, b = 1.0, 0.0
        cur_loss = self._loss(z, y, a, b)
        for _ in range(30):
            q = _sigmoid(a * z + b)
            w = np.maximum(q * (1.0 - q), 1e-5)
            g0 = float(np.sum((q - y) * z)) + 2e-2 * (a - 1.0)
            g1 = float(np.sum(q - y)) + 2e-2 * b
            h00 = float(np.sum(w * z * z)) + 2e-2
            h01 = float(np.sum(w * z))
            h11 = float(np.sum(w)) + 2e-2
            det = h00 * h11 - h01 * h01
            if abs(det) < 1e-12:
                break
            da = (h11 * g0 - h01 * g1) / det
            db = (-h01 * g0 + h00 * g1) / det
            alpha = 1.0
            moved = False
            while alpha >= 1e-3:
                ca = max(0.05, a - alpha * da)
                cb = b - alpha * db
                cl = self._loss(z, y, ca, cb)
                if np.isfinite(cl) and cl <= cur_loss + 1e-7:
                    a, b, cur_loss, moved = ca, cb, cl, True
                    break
                alpha *= 0.5
            if not moved or alpha * (abs(da) + abs(db)) < 1e-6:
                break
        self.a_, self.b_ = float(a), float(b)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a_ * _logit(np.asarray(p, dtype=np.float64)) + self.b_)


class IsotonicPAVACalibrator:
    def __init__(self, n_quantiles: int = 100) -> None:
        self.n_quantiles = int(n_quantiles)
        self.xs_: np.ndarray | None = None
        self.ys_: np.ndarray | None = None

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "IsotonicPAVACalibrator":
        p = np.asarray(p_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.float64)
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, self.n_quantiles + 1)))
        idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, len(edges) - 2)
        nb = len(edges) - 1
        cnt = np.bincount(idx, minlength=nb).astype(np.float64)
        ys = np.bincount(idx, weights=y, minlength=nb).astype(np.float64)
        ps = np.bincount(idx, weights=p, minlength=nb).astype(np.float64)
        keep = cnt > 0
        blocks: list[list[float]] = []
        for w, ysum, psum in zip(cnt[keep], ys[keep], ps[keep]):
            blocks.append([float(w), float(ysum), float(psum)])
            while len(blocks) >= 2 and (blocks[-2][1] / blocks[-2][0]) > (blocks[-1][1] / blocks[-1][0]):
                b2 = blocks.pop()
                blocks[-1][0] += b2[0]
                blocks[-1][1] += b2[1]
                blocks[-1][2] += b2[2]
        self.xs_ = np.asarray([b[2] / b[0] for b in blocks], dtype=np.float64)
        self.ys_ = np.asarray([b[1] / b[0] for b in blocks], dtype=np.float64)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        assert self.xs_ is not None and self.ys_ is not None
        return np.clip(np.interp(np.asarray(p, dtype=np.float64), self.xs_, self.ys_), 1e-6, 1.0 - 1e-6)
