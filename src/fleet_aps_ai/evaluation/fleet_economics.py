"""Official IDA 2016 50:1 cost matrix + illustrative Remote Diagnostics HITL."""

from __future__ import annotations

from typing import Any

import numpy as np

from fleet_aps_ai.config import (
    BAYES_THRESHOLD,
    COST_FN_EUR,
    COST_FP_EUR,
    COST_HITL_EUR,
    HITL_CATCH_RATE,
    HITL_FP_CONFIRM_RATE,
)
from fleet_aps_ai.evaluation.benchmark import FittedFleetBundle


def _eval_policy(y: np.ndarray, direct: np.ndarray, hitl: np.ndarray | None = None) -> dict[str, Any]:
    yi = np.asarray(y, dtype=np.int32)
    db = np.asarray(direct, dtype=bool)
    hb = np.zeros_like(db) if hitl is None else (np.asarray(hitl, dtype=bool) & (~db))

    tp_d = int((db & (yi == 1)).sum())
    fp_d = int((db & (yi == 0)).sum())
    tp_h = int((hb & (yi == 1)).sum())
    fp_h = int((hb & (yi == 0)).sum())
    no_pos = int((~(db | hb) & (yi == 1)).sum())

    caught = tp_d + HITL_CATCH_RATE * tp_h
    missed = no_pos + (1.0 - HITL_CATCH_RATE) * tp_h
    false_chk = fp_d + HITL_FP_CONFIRM_RATE * fp_h
    n_h = int(hb.sum())

    fn_cost = missed * COST_FN_EUR
    fp_cost = false_chk * COST_FP_EUR
    h_cost = n_h * COST_HITL_EUR
    total = fn_cost + fp_cost + h_cost
    return {
        "total_cost_eur": round(float(total), 2),
        "fn_cost_eur": round(float(fn_cost), 2),
        "fp_cost_eur": round(float(fp_cost), 2),
        "hitl_cost_eur": round(float(h_cost), 2),
        "catch_rate_pct": round(100.0 * caught / max(int(yi.sum()), 1), 2),
        "missed_failures": round(float(missed), 1),
        "false_inspections": round(float(false_chk), 1),
        "hitl_trucks": n_h,
        "direct_workshop": int(db.sum()),
        "hitl_pct": round(100.0 * n_h / len(yi), 2),
    }


def run_fleet_economics(y_test: np.ndarray, bundle: FittedFleetBundle) -> dict[str, Any]:
    p = bundle.p_test_gbt_platt
    in_0, in_1 = bundle.conf_mondrian.predict_sets(p)

    policies = {
        "no_maintenance": _eval_policy(y_test, np.zeros_like(y_test, dtype=bool)),
        "check_all_trucks": _eval_policy(y_test, np.ones_like(y_test, dtype=bool)),
        "gbt_thr_050": _eval_policy(y_test, p >= 0.50),
        "irls_bayes_optimal": _eval_policy(y_test, bundle.p_test_irls_169 >= BAYES_THRESHOLD),
        "gbt_bayes_optimal": _eval_policy(y_test, p >= BAYES_THRESHOLD),
        "mondrian_hitl": _eval_policy(y_test, in_1 & (~in_0), in_1 & in_0),
    }
    base = policies["no_maintenance"]["total_cost_eur"]
    for v in policies.values():
        v["savings_vs_none_pct"] = round(100.0 * (base - v["total_cost_eur"]) / base, 2)

    sweep_thrs = np.concatenate([np.array([0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05]), np.linspace(0.08, 0.50, 12)])
    sweep = []
    for t in sweep_thrs:
        res = _eval_policy(y_test, p >= t)
        sweep.append({"threshold": round(float(t), 4), "total_cost_eur": res["total_cost_eur"], "catch_rate_pct": res["catch_rate_pct"]})

    return {
        "disclaimer": (
            "FP (€10) y FN (€500) siguen la matriz oficial IDA 2016 (50:1). "
            "El nivel Remote Diagnostics HITL (€2.50/camión, 75% captura / 15% confirmación FP) es ilustrativo."
        ),
        "assumptions": {
            "cost_fp_eur": COST_FP_EUR,
            "cost_fn_eur": COST_FN_EUR,
            "cost_hitl_eur": COST_HITL_EUR,
            "hitl_catch_rate": HITL_CATCH_RATE,
            "hitl_fp_confirm_rate": HITL_FP_CONFIRM_RATE,
            "bayes_threshold": round(float(BAYES_THRESHOLD), 4),
            "test_trucks": int(len(y_test)),
            "test_failures": int(y_test.sum()),
        },
        "policies": policies,
        "threshold_sweep": sweep,
    }
