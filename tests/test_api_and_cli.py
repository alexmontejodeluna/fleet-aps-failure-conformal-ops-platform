"""FastAPI endpoints & scoring tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from fleet_aps_ai.api.app import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_read_endpoints() -> None:
    assert client.get("/health").status_code == 200
    assert client.get("/dataset/summary").json()["bronze_total_cycles"] == 76_000
    assert len(client.get("/dataset/assertions").json()) == 8
    assert client.get("/ledger/verify").json()["valid"] is True
    assert client.get("/equity/fleet").status_code == 200


def test_predict_real_aps_failure_sample() -> None:
    sample = json.loads((ROOT / "examples" / "sample_aps_failure_truck.json").read_text(encoding="utf-8"))
    r = client.post("/predict/aps-failure", json={"usage_quartile": sample["usage_quartile"], "features": sample["features"]})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["failure_prob"] <= 1.0
    assert body["decision"] in {"CLEAR", "REMOTE_DIAGNOSTICS_HITL", "WORKSHOP_NOW"}


def test_predict_rejects_empty_features() -> None:
    assert client.post("/predict/aps-failure", json={"features": {}}).status_code == 422
