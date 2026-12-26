"""IDA 2016 50:1 economics, conformal & equity tests."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_bayes_optimal_beats_no_maint_and_thr_050() -> None:
    pol = METRICS["economics"]["policies"]
    assert pol["gbt_bayes_optimal"]["total_cost_eur"] < pol["no_maintenance"]["total_cost_eur"]
    assert pol["gbt_bayes_optimal"]["total_cost_eur"] < pol["gbt_thr_050"]["total_cost_eur"]
    assert len(METRICS["economics"]["threshold_sweep"]) == 20


def test_mondrian_protects_minority_failures() -> None:
    c = METRICS["benchmark"]["conformal"]
    assert c["mondrian"]["coverage_y1"] >= c["marginal"]["coverage_y1"]
    assert c["mondrian"]["coverage_y1"] >= 0.88


def test_equity_quartiles_and_regimes() -> None:
    eq = METRICS["equity"]
    assert len(eq["by_usage_quartile"]) == 4
    assert len(eq["by_telemetry_regime"]) >= 2
    assert eq["mit_delta_fpr_pp"] <= eq["raw_delta_fpr_pp"]
