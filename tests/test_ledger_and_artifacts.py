"""Audit ledger, 3 PNG charts, dossier & offline 7-tab Studio checks."""

from __future__ import annotations

import json
from pathlib import Path

from fleet_aps_ai.governance.ledger import AuditLedger

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_ledger_valid_and_rich() -> None:
    led = AuditLedger(ROOT / "results" / "audit_ledger.sqlite").verify()
    assert led["valid"] is True and led["rows"] >= 60


def test_three_charts_and_dossier_exist() -> None:
    assert len(METRICS["charts"]) == 3
    for ch in METRICS["charts"]:
        p = ROOT / "assets" / ch
        assert p.exists() and p.stat().st_size > 40_000
    assert (ROOT / "results" / "iso55000_industrial_ai_dossier.md").exists()


def test_studio_has_seven_tabs() -> None:
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert html.count('data-tab="') == 7
    assert "Alejandro Montejo de Luna" in html
