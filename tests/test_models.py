"""Pure-NumPy models, calibration & Mondrian conformal unit tests."""

from __future__ import annotations

import numpy as np

from fleet_aps_ai.models.calibration import IsotonicPAVACalibrator, PlattCalibrator, roc_auc_score
from fleet_aps_ai.models.conformal import SplitConformalClassifier
from fleet_aps_ai.models.gbt import FastBinnedGBTClassifier
from fleet_aps_ai.models.logistic import IRLSLogisticRegression
from fleet_aps_ai.models.preprocessing import LogRobustScaler


def test_log_robust_scaler_handles_heavy_tails() -> None:
    X = np.array([[0.0, 1.0], [10.0, 1e6], [100.0, 2.0], [1000.0, 5.0]])
    Z = LogRobustScaler(clip=8.0).fit_transform(X)
    assert np.all(np.abs(Z) <= 8.0)


def test_irls_separates_fixture() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + X[:, 1] > 0.0).astype(np.int32)
    clf = IRLSLogisticRegression(l2=1.0).fit(X, y)
    assert roc_auc_score(y, clf.predict_proba(X)) > 0.97


def test_fast_gbt_learns_xor() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(500, 3)).astype(np.float32)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(np.int32)
    clf = FastBinnedGBTClassifier(n_estimators=25, max_depth=3, n_bins=20, min_samples_leaf=20, subsample=1.0, seed=5).fit(X, y)
    assert roc_auc_score(y, clf.predict_proba(X)) > 0.88


def test_calibrators_and_mondrian_bounds() -> None:
    rng = np.random.default_rng(9)
    p = rng.uniform(0.01, 0.99, 400)
    y = (rng.uniform(size=400) < p).astype(np.int32)
    assert np.all((PlattCalibrator().fit(p, y).transform(p) >= 0.0))
    assert np.all((IsotonicPAVACalibrator(30).fit(p, y).transform(p) <= 1.0))
    ev = SplitConformalClassifier(alpha=0.05, mondrian=True).fit(p[:200], y[:200]).evaluate(p[200:], y[200:])
    assert 0.0 <= ev["coverage_y1"] <= 1.0
