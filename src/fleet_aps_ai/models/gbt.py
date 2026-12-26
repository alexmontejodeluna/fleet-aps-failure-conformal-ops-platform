"""Fast pure-NumPy histogram GBT (uint8 bins + bincount + row subsampling)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


@dataclass
class _Node:
    feature: int = -1
    threshold: float = 0.0
    value: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None


class FastBinnedGBTClassifier:
    def __init__(
        self,
        n_estimators: int = 55,
        learning_rate: float = 0.09,
        max_depth: int = 3,
        n_bins: int = 32,
        min_samples_leaf: int = 80,
        reg_lambda: float = 5.0,
        subsample: float = 0.30,
        seed: int = 2026,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.n_bins = int(n_bins)
        self.min_samples_leaf = int(min_samples_leaf)
        self.reg_lambda = float(reg_lambda)
        self.subsample = float(subsample)
        self.seed = int(seed)
        self.edges_: list[np.ndarray] = []
        self.trees_: list[_Node] = []
        self.init_score_: float = 0.0

    def _fit_bins(self, X: np.ndarray) -> np.ndarray:
        n, p = X.shape
        Xb = np.empty((n, p), dtype=np.uint8)
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        self.edges_ = []
        for j in range(p):
            col = X[:, j]
            e = np.unique(np.quantile(col, qs))
            self.edges_.append(e.astype(np.float32))
            Xb[:, j] = np.searchsorted(e, col, side="right").astype(np.uint8)
        return Xb

    def _best_split(self, Xb: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray) -> tuple[int, int]:
        G_tot = float(g[idx].sum())
        H_tot = float(h[idx].sum())
        base = (G_tot * G_tot) / (H_tot + self.reg_lambda)
        best_gain = 1e-6
        best_f, best_b = -1, -1
        n_sub = len(idx)
        g_sub, h_sub = g[idx], h[idx]
        min_l, lam = self.min_samples_leaf, self.reg_lambda

        for j in range(Xb.shape[1]):
            nb = len(self.edges_[j]) + 1
            if nb <= 1:
                continue
            bj = Xb[idx, j]
            cnt = np.bincount(bj, minlength=nb)
            gh = np.bincount(bj, weights=g_sub, minlength=nb)
            hh = np.bincount(bj, weights=h_sub, minlength=nb)
            cl = np.cumsum(cnt)[:-1]
            cr = n_sub - cl
            valid = (cl >= min_l) & (cr >= min_l)
            if not np.any(valid):
                continue
            gl = np.cumsum(gh)[:-1]
            hl = np.cumsum(hh)[:-1]
            gains = (gl * gl) / (hl + lam) + ((G_tot - gl) ** 2) / ((H_tot - hl) + lam) - base
            gains = np.where(valid, gains, -np.inf)
            k = int(np.argmax(gains))
            if gains[k] > best_gain:
                best_gain = float(gains[k])
                best_f, best_b = j, k
        return best_f, best_b

    def _build(self, Xb: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, depth: int) -> _Node:
        G_tot = float(g[idx].sum())
        H_tot = float(h[idx].sum())
        val = -G_tot / (H_tot + self.reg_lambda)
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return _Node(value=val)
        f, b = self._best_split(Xb, g, h, idx)
        if f < 0:
            return _Node(value=val)
        mask = Xb[idx, f] <= b
        li, ri = idx[mask], idx[~mask]
        if len(li) < self.min_samples_leaf or len(ri) < self.min_samples_leaf:
            return _Node(value=val)
        return _Node(
            feature=f,
            threshold=float(self.edges_[f][b]),
            value=val,
            left=self._build(Xb, g, h, li, depth + 1),
            right=self._build(Xb, g, h, ri, depth + 1),
        )

    def _pred_tree(self, node: _Node, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=np.float64)
        stack: list[tuple[_Node, np.ndarray]] = [(node, np.arange(len(X)))]
        while stack:
            cur, idx = stack.pop()
            if cur.left is None or cur.right is None or len(idx) == 0:
                out[idx] = cur.value
                continue
            m = X[idx, cur.feature] <= cur.threshold
            if np.any(m):
                stack.append((cur.left, idx[m]))
            if np.any(~m):
                stack.append((cur.right, idx[~m]))
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FastBinnedGBTClassifier":
        Xf = np.asarray(X, dtype=np.float32)
        yf = np.asarray(y, dtype=np.float64)
        n = len(yf)
        pm = float(np.clip(yf.mean(), 1e-5, 1.0 - 1e-5))
        self.init_score_ = float(np.log(pm / (1.0 - pm)))
        Xb = self._fit_bins(Xf)
        raw = np.full(n, self.init_score_, dtype=np.float64)
        self.trees_ = []
        rng = np.random.default_rng(self.seed)
        sub_n = max(1000, int(n * self.subsample)) if self.subsample < 1.0 else n
        for _ in range(self.n_estimators):
            p = _sigmoid(raw)
            g = p - yf
            h = np.maximum(p * (1.0 - p), 1e-5)
            idx = rng.choice(n, size=sub_n, replace=False) if sub_n < n else np.arange(n)
            tree = self._build(Xb, g, h, idx, 0)
            self.trees_.append(tree)
            raw += self.learning_rate * self._pred_tree(tree, Xf)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float32)
        raw = np.full(len(Xf), self.init_score_, dtype=np.float64)
        for tree in self.trees_:
            raw += self.learning_rate * self._pred_tree(tree, Xf)
        return _sigmoid(raw)
