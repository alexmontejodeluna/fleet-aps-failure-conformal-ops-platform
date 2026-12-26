"""Pure-NumPy L2-regularized IRLS logistic regression."""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class IRLSLogisticRegression:
    def __init__(self, l2: float = 25.0, max_iter: int = 30, tol: float = 1e-5) -> None:
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _loss(self, Xb: np.ndarray, yd: np.ndarray, w: np.ndarray) -> float:
        z = np.clip(Xb @ w, -35.0, 35.0)
        ll = float(np.sum(np.logaddexp(0.0, z) - yd * z))
        pen = 0.5 * self.l2 * float(np.dot(w[1:], w[1:]))
        return ll + pen

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IRLSLogisticRegression":
        Xd = np.asarray(X, dtype=np.float64)
        yd = np.asarray(y, dtype=np.float64)
        n, p = Xd.shape
        Xb = np.column_stack([np.ones(n, dtype=np.float64), Xd])
        w = np.zeros(p + 1, dtype=np.float64)
        pm = float(np.clip(yd.mean(), 1e-5, 1.0 - 1e-5))
        w[0] = np.log(pm / (1.0 - pm))
        reg = np.eye(p + 1, dtype=np.float64) * self.l2
        reg[0, 0] = 0.0
        cur_loss = self._loss(Xb, yd, w)

        for _ in range(self.max_iter):
            prob = _sigmoid(Xb @ w)
            wt = np.maximum(prob * (1.0 - prob), 1e-5)
            grad = Xb.T @ (prob - yd) + reg @ w
            hess = (Xb * wt[:, None]).T @ Xb + reg + np.eye(p + 1) * 1e-3
            step = np.linalg.solve(hess, grad)
            # Clip overly large Newton steps & backtrack to guarantee monotonic loss drop
            step_norm = float(np.linalg.norm(step))
            if step_norm > 8.0:
                step = step * (8.0 / step_norm)
            alpha = 1.0
            accepted = False
            while alpha >= 1e-3:
                cand = w - alpha * step
                cand_loss = self._loss(Xb, yd, cand)
                if np.isfinite(cand_loss) and cand_loss <= cur_loss + 1e-7:
                    w = cand
                    cur_loss = cand_loss
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or float(np.max(np.abs(alpha * step))) < self.tol:
                break
        self.intercept_ = float(w[0])
        self.coef_ = w[1:].copy()
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.decision_function(X))

    def to_dict(self) -> dict[str, object]:
        assert self.coef_ is not None
        return {"l2": self.l2, "intercept": float(self.intercept_), "coef": [float(v) for v in self.coef_]}
