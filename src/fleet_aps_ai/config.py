"""Core constants for fleet-aps-failure-conformal-ops-platform (UCI #421)."""

from __future__ import annotations

from pathlib import Path

RAW_ZIP_NAME = "scania_aps_uci421.zip"
RAW_ZIP_URL = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
EXPECTED_ZIP_BYTES = 56_618_034
EXPECTED_ZIP_SHA256 = "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89"
DATASET_DOI = "10.24432/C51S51"
DATASET_NAME = "UCI #421 APS Failure at Scania Trucks"

DATA_RAW_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
ASSETS_DIR = Path("assets")
DOCS_DIR = Path("docs")
EXAMPLES_DIR = Path("examples")

WAREHOUSE_FILENAME = "fleet_aps_warehouse.sqlite"
LEDGER_FILENAME = "audit_ledger.sqlite"
METRICS_FILENAME = "metrics.json"
DOSSIER_FILENAME = "iso55000_industrial_ai_dossier.md"
STUDIO_FILENAME = "index.html"

# Official IDA 2016 Challenge cost matrix (50:1 asymmetry)
COST_FP_EUR = 10.0
COST_FN_EUR = 500.0
# Illustrative Remote Diagnostics HITL tier
COST_HITL_EUR = 2.50
HITL_CATCH_RATE = 0.75
HITL_FP_CONFIRM_RATE = 0.15

CONFORMAL_ALPHA = 0.05
BAYES_THRESHOLD = COST_FP_EUR / (COST_FP_EUR + COST_FN_EUR)  # 10 / 510 ~ 0.0196

HISTOGRAM_FAMILIES = ("ag", "ay", "az", "ba", "cn", "cs", "ee")
SEED = 2026
