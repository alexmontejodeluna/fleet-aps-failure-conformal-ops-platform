"""Warehouse & 8 SQL integrity assertions (UCI #421)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_zero_synthetic_and_official_counts() -> None:
    ds = METRICS["dataset"]
    assert METRICS["synthetic_rows"] == 0
    assert ds["bronze_total_cycles"] == 76_000
    assert ds["train_official_cycles"] == 60_000 and ds["train_official_pos"] == 1_000
    assert ds["test_official_cycles"] == 16_000 and ds["test_official_pos"] == 375


def test_all_eight_sql_assertions_pass() -> None:
    assert len(METRICS["sql_assertions"]) == 8
    assert all(a["passed"] for a in METRICS["sql_assertions"])


def test_constant_and_high_missing_sensors_flagged() -> None:
    ds = METRICS["dataset"]
    assert ds["quarantined_constant_sensors"] == ["cd_000"]
    assert len(ds["high_missing_gt50_sensors"]) == 8
    assert ds["train_missing_cells"] == 850_015


def test_mnar_ratio_exceeds_2x() -> None:
    assert METRICS["dataset"]["mnar_missing_ratio"] > 2.0
