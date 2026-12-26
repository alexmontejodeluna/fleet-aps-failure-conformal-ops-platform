"""4-quartile usage & 3-regime telemetry equity audit + Equal-FPR mitigation."""

from __future__ import annotations

from typing import Any

import numpy as np

from fleet_aps_ai.config import BAYES_THRESHOLD, COST_FN_EUR, COST_FP_EUR
from fleet_aps_ai.data.ingest import FleetAPSData
from fleet_aps_ai.evaluation.benchmark import FittedFleetBundle
from fleet_aps_ai.models.calibration import binary_metrics


def _verdict(dfpr: float) -> str:
    if dfpr <= 5.0:
        return "PASS"
    if dfpr <= 10.0:
        return "REVIEW_REQUIRED"
    return "FAIL"


def run_fleet_equity(data: FleetAPSData, bundle: FittedFleetBundle) -> dict[str, Any]:
    ca = data.split == "cal"
    te = data.split == "test"
    y_ca, y_te = data.y[ca], data.y[te]
    p_ca, p_te = bundle.p_cal_gbt_platt, bundle.p_test_gbt_platt
    q_ca, q_te = data.usage_quartile[ca], data.usage_quartile[te]
    r_te = data.telemetry_regime[te]

    target_fpr = float((p_ca[y_ca == 0] >= BAYES_THRESHOLD).mean())
    quartiles = []
    for qn in ("Q1_Light", "Q2_Medium", "Q3_Heavy", "Q4_Extreme"):
        mc = q_ca == qn
        mt = q_te == qn
        bm = binary_metrics(y_te[mt], p_te[mt], threshold=BAYES_THRESHOLD)
        cost_pt = (bm["fp"] * COST_FP_EUR + bm["fn"] * COST_FN_EUR) / max(int(mt.sum()), 1)
        pneg = p_ca[mc & (y_ca == 0)]
        eq_thr = float(np.quantile(pneg, np.clip(1.0 - target_fpr, 0.01, 0.999))) if len(pneg) else BAYES_THRESHOLD
        bm_mit = binary_metrics(y_te[mt], p_te[mt], threshold=eq_thr)
        quartiles.append(
            {
                "quartile": qn,
                "test_trucks": int(mt.sum()),
                "failure_pct": round(100.0 * float(y_te[mt].mean()), 3),
                "raw_fpr_pct": round(100.0 * bm["fpr"], 2),
                "raw_tpr_pct": round(100.0 * bm["tpr"], 2),
                "mit_fpr_pct": round(100.0 * bm_mit["fpr"], 2),
                "mit_tpr_pct": round(100.0 * bm_mit["tpr"], 2),
                "equal_fpr_threshold": round(eq_thr, 4),
                "cost_per_truck_eur": round(float(cost_pt), 2),
            }
        )

    regimes = []
    for rn in ("Complete", "Moderate", "Degraded"):
        mt = r_te == rn
        if int(mt.sum()) == 0:
            continue
        bm = binary_metrics(y_te[mt], p_te[mt], threshold=BAYES_THRESHOLD)
        cost_pt = (bm["fp"] * COST_FP_EUR + bm["fn"] * COST_FN_EUR) / max(int(mt.sum()), 1)
        regimes.append(
            {
                "regime": rn,
                "test_trucks": int(mt.sum()),
                "failure_pct": round(100.0 * float(y_te[mt].mean()), 3),
                "fpr_pct": round(100.0 * bm["fpr"], 2),
                "tpr_pct": round(100.0 * bm["tpr"], 2),
                "roc_auc": bm["roc_auc"],
                "cost_per_truck_eur": round(float(cost_pt), 2),
            }
        )

    rf = [q["raw_fpr_pct"] for q in quartiles]
    mf = [q["mit_fpr_pct"] for q in quartiles]
    rt = [q["raw_tpr_pct"] for q in quartiles]
    mt_l = [q["mit_tpr_pct"] for q in quartiles]
    raw_dfpr = round(max(rf) - min(rf), 2)
    mit_dfpr = round(max(mf) - min(mf), 2)

    return {
        "bayes_threshold": round(float(BAYES_THRESHOLD), 4),
        "target_cal_fpr_pct": round(100.0 * target_fpr, 2),
        "raw_delta_fpr_pp": raw_dfpr,
        "raw_delta_tpr_pp": round(max(rt) - min(rt), 2),
        "raw_verdict": _verdict(raw_dfpr),
        "mit_delta_fpr_pp": mit_dfpr,
        "mit_delta_tpr_pp": round(max(mt_l) - min(mt_l), 2),
        "mit_verdict": _verdict(mit_dfpr),
        "by_usage_quartile": quartiles,
        "by_telemetry_regime": regimes,
    }
