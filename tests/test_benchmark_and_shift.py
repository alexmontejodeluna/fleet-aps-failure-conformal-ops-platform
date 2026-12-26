"""6-model benchmark, 5-fold CV, MNAR & Q1-Q3 -> Q4 shift assertions."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_full_gbt_beats_aa000_baseline() -> None:
    m = METRICS["benchmark"]["models"]
    assert m["full_169_clean_gbt_platt"]["roc_auc"] > m["usage_counter_aa000_baseline"]["roc_auc"]
    assert m["full_169_clean_gbt_platt"]["roc_auc"] > 0.95


def test_cv_5fold_and_blackout_populated() -> None:
    cv = METRICS["benchmark"]["cv_5fold"]
    assert len(cv["folds"]) == 5
    assert cv["gbt_roc_mean"] > 0.95
    assert METRICS["benchmark"]["mnar_audit"]["blackout_masked_sensors"] >= 2


def test_domain_shift_q4_recorded() -> None:
    sh = METRICS["benchmark"]["domain_shift_q4"]
    assert sh["q4_test_rows"] > 1000
    assert sh["q4_platt"]["roc_auc"] > 0.85
