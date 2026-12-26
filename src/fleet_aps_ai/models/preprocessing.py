"""Signed log1p + median/IQR scaler for heavy-tailed truck telemetry counters."""

from __future__ import annotations

import numpy as np


class LogRobustScaler:
    def __init__(self, clip: float = 8.0) -> None:
        self.clip = float(clip)
        self.median_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    @staticmethod
    def _slog(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return np.sign(arr) * np.log1p(np.abs(arr))

    def fit(self, X: np.ndarray) -> "LogRobustScaler":
        L = self._slog(X)
        self.median_ = np.nanmedian(L, axis=0)
        q25 = np.nanpercentile(L, 25, axis=0)
        q75 = np.nanpercentile(L, 75, axis=0)
        iqr = q75 - q25
        std = np.nanstd(L, axis=0)
        self.scale_ = np.where(iqr > 1e-6, iqr / 1.349, np.where(std > 1e-6, std, 1.0))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.median_ is not None and self.scale_ is not None
        L = self._slog(X)
        L = np.where(np.isnan(L), self.median_, L)
        return np.clip((L - self.median_) / self.scale_, -self.clip, self.clip)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> dict[str, object]:
        assert self.median_ is not None and self.scale_ is not None
        return {"clip": self.clip, "median": [float(v) for v in self.median_], "scale": [float(v) for v in self.scale_]}
