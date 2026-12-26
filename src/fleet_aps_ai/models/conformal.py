"""Marginal & Mondrian split conformal prediction."""

from __future__ import annotations

import math

import numpy as np


def _fsq(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    q = min(max(math.ceil((n + 1) * (1.0 - alpha)) / n, 0.0), 1.0)
    return float(np.quantile(scores, q, method="higher"))


class SplitConformalClassifier:
    def __init__(self, alpha: float = 0.05, mondrian: bool = True) -> None:
        self.alpha = float(alpha)
        self.mondrian = bool(mondrian)
        self.q_global_, self.q0_, self.q1_ = 0.5, 0.5, 0.5

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "SplitConformalClassifier":
        p = np.clip(np.asarray(p_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_cal, dtype=np.int32)
        self.q_global_ = _fsq(np.where(y == 1, 1.0 - p, p), self.alpha)
        self.q0_ = _fsq(p[y == 0], self.alpha)
        self.q1_ = _fsq(1.0 - p[y == 1], self.alpha)
        return self

    def predict_sets(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.mondrian:
            return pc <= self.q0_, (1.0 - pc) <= self.q1_
        return pc <= self.q_global_, (1.0 - pc) <= self.q_global_

    def evaluate(self, p_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
        y = np.asarray(y_test, dtype=np.int32)
        in_0, in_1 = self.predict_sets(p_test)
        cov = np.where(y == 1, in_1, in_0)
        both = in_0 & in_1
        empty = (~in_0) & (~in_1)
        return {
            "alpha": self.alpha,
            "target_coverage": round(1.0 - self.alpha, 4),
            "mondrian": self.mondrian,
            "q0": round(self.q0_ if self.mondrian else self.q_global_, 4),
            "q1": round(self.q1_ if self.mondrian else self.q_global_, 4),
            "marginal_coverage": round(float(cov.mean()), 4),
            "coverage_y0": round(float(in_0[y == 0].mean()), 4) if np.any(y == 0) else 0.0,
            "coverage_y1": round(float(in_1[y == 1].mean()), 4) if np.any(y == 1) else 0.0,
            "abstain_hitl_pct": round(100.0 * float(both.mean()), 2),
            "empty_set_pct": round(100.0 * float(empty.mean()), 2),
        }
