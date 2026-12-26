"""FastAPI inference and governance service (15 endpoints)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fleet_aps_ai.config import BAYES_THRESHOLD, LEDGER_FILENAME, METRICS_FILENAME, RESULTS_DIR
from fleet_aps_ai.governance.ledger import AuditLedger

app = FastAPI(title="Fleet APS Failure Conformal Ops API", version="1.0.0")
_BASE = Path(__file__).resolve().parents[3]


def _load(name: str) -> dict[str, Any]:
    p = _BASE / RESULTS_DIR / name
    if not p.exists():
        raise HTTPException(status_code=503, detail=f"Missing artifact: {name}. Run 'fleet-ai run' first.")
    return json.loads(p.read_text(encoding="utf-8"))


class ScoreRequest(BaseModel):
    usage_quartile: str = Field("Q4_Extreme")
    features: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "1.0.0", "author": "Alejandro Montejo de Luna"}


@app.get("/dataset/summary")
def dataset_summary() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["dataset"]


@app.get("/dataset/assertions")
def dataset_assertions() -> list[dict[str, Any]]:
    return _load(METRICS_FILENAME)["sql_assertions"]


@app.get("/sensors/audit")
def sensors_audit() -> list[dict[str, Any]]:
    return _load(METRICS_FILENAME)["dataset"]["top12_missing_sensors"]


@app.get("/models/benchmark")
def models_benchmark() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["models"]


@app.get("/models/cv")
def models_cv() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["cv_5fold"]


@app.get("/models/mnar-audit")
def models_mnar_audit() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["mnar_audit"]


@app.get("/models/shift-q4")
def models_shift_q4() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["domain_shift_q4"]


@app.get("/conformal/summary")
def conformal_summary() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["conformal"]


@app.get("/economics/policies")
def economics_policies() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["economics"]


@app.get("/equity/fleet")
def equity_fleet() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["equity"]


@app.get("/explain/global")
def explain_global() -> dict[str, Any]:
    ex = _load(METRICS_FILENAME)["explainability"]
    return {"permutation_top12": ex["permutation_top12"], "family_importance": ex["family_importance"]}


@app.get("/explain/case")
def explain_case() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["explainability"]["real_failure_case"]


@app.get("/ledger/verify")
def ledger_verify() -> dict[str, Any]:
    p = _BASE / RESULTS_DIR / LEDGER_FILENAME
    if not p.exists():
        raise HTTPException(status_code=503, detail="Audit ledger missing.")
    return AuditLedger(p).verify()


@app.post("/predict/aps-failure")
def predict_aps(req: ScoreRequest) -> dict[str, Any]:
    if not req.features:
        raise HTTPException(status_code=422, detail="features dict cannot be empty")
    art = _load("serving_model.json")
    names = art["feature_names_169"]
    meds = art["train_medians"]
    x = np.asarray([float(req.features.get(n, meds[i])) for i, n in enumerate(names)], dtype=np.float64)
    slog = np.sign(x) * np.log1p(np.abs(x))
    z = np.clip((slog - np.asarray(art["scaler"]["median"])) / np.asarray(art["scaler"]["scale"]), -float(art["scaler"]["clip"]), float(art["scaler"]["clip"]))
    logit = float(art["irls"]["intercept"] + z @ np.asarray(art["irls"]["coef"]))
    p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, logit))))
    q0, q1 = float(art["conformal_mondrian"]["q0"]), float(art["conformal_mondrian"]["q1"])
    in0, in1 = p <= q0, (1.0 - p) <= q1
    decision = "WORKSHOP_NOW" if (in1 and not in0) else ("REMOTE_DIAGNOSTICS_HITL" if (in1 and in0) else "CLEAR")
    eq_thr = float(art["equal_fpr_thresholds"].get(req.usage_quartile, BAYES_THRESHOLD))
    return {
        "usage_quartile": req.usage_quartile,
        "failure_prob": round(p, 4),
        "log_odds": round(logit, 4),
        "conformal_set": [c for c, inc in ((0, in0), (1, in1)) if inc],
        "decision": decision,
        "equal_fpr_threshold": round(eq_thr, 4),
        "bayes_alert": p >= BAYES_THRESHOLD,
        "model": "full_169_clean_irls (portable artifact)",
    }
