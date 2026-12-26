"""Global permutation importance (Top-12 + family rollup) & real failure waterfall."""

from __future__ import annotations

from typing import Any

import numpy as np

from fleet_aps_ai.config import HISTOGRAM_FAMILIES, SEED
from fleet_aps_ai.data.ingest import FleetAPSData
from fleet_aps_ai.evaluation.benchmark import FittedFleetBundle
from fleet_aps_ai.models.calibration import roc_auc_score


def run_explainability(data: FleetAPSData, bundle: FittedFleetBundle, n_sample: int = 8_000) -> dict[str, Any]:
    te = data.split == "test"
    X_te = data.X_169[te]
    y_te = data.y[te]
    n_miss_te = data.n_missing[te]
    q_te = data.usage_quartile[te]

    rng = np.random.default_rng(SEED)
    pos_i = np.flatnonzero(y_te == 1)
    neg_i = np.flatnonzero(y_te == 0)
    neg_sub = rng.choice(neg_i, size=min(len(neg_i), n_sample - len(pos_i)), replace=False)
    idx = np.concatenate([pos_i, neg_sub])
    Xs, ys = X_te[idx].copy(), y_te[idx]

    base_auc = roc_auc_score(ys, bundle.platt_gbt.transform(bundle.gbt_169.predict_proba(Xs)))
    # Restrict permutation test to sensors referenced by the GBT trees for exact speed
    used_feats: set[int] = set()
    for tree in bundle.gbt_169.trees_:
        stack = [tree]
        while stack:
            node = stack.pop()
            if node.feature >= 0:
                used_feats.add(node.feature)
            if node.left is not None:
                stack.append(node.left)
            if node.right is not None:
                stack.append(node.right)

    perm_rows = []
    fam_totals: dict[str, float] = {f: 0.0 for f in HISTOGRAM_FAMILIES}
    fam_totals["counters_other"] = 0.0
    for j in sorted(used_feats):
        Xp = Xs.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        drop = float(base_auc - roc_auc_score(ys, bundle.platt_gbt.transform(bundle.gbt_169.predict_proba(Xp))))
        name = data.feature_names_169[j]
        fam = name.split("_")[0]
        if fam in fam_totals:
            fam_totals[fam] += max(drop, 0.0)
        else:
            fam_totals["counters_other"] += max(drop, 0.0)
        perm_rows.append({"sensor": name, "family": fam, "roc_auc_drop": round(drop, 5)})
    perm_rows.sort(key=lambda r: -r["roc_auc_drop"])

    # Pick 1 real APS failure (y=1) with high GBT probability for local IRLS waterfall
    pos_scores = bundle.p_test_gbt_platt[pos_i]
    pick = int(pos_i[np.argsort(pos_scores)[len(pos_i) * 3 // 4]])
    x_row = X_te[pick]
    xz = bundle.scaler_169.transform(x_row[None, :])[0]
    assert bundle.irls_169.coef_ is not None
    contribs = xz * bundle.irls_169.coef_
    top_k = np.argsort(-np.abs(contribs))[:10]
    waterfall = [
        {
            "sensor": data.feature_names_169[int(j)],
            "raw_value": round(float(x_row[int(j)]), 2),
            "log_odds": round(float(contribs[int(j)]), 4),
        }
        for j in top_k
    ]

    case = {
        "test_row_index": pick,
        "actual_failure": 1,
        "usage_quartile": str(q_te[pick]),
        "missing_sensors_count": int(n_miss_te[pick]),
        "aa_000": round(float(x_row[data.feature_names_169.index("aa_000")]), 1),
        "gbt_platt_prob": round(float(bundle.p_test_gbt_platt[pick]), 4),
        "irls_prob": round(float(bundle.p_test_irls_169[pick]), 4),
        "irls_intercept": round(float(bundle.irls_169.intercept_), 4),
        "waterfall_top10": waterfall,
        "features": {data.feature_names_169[j]: round(float(x_row[j]), 2) for j in range(len(data.feature_names_169))},
    }

    return {
        "sample_size": int(len(ys)),
        "baseline_roc_auc": round(float(base_auc), 4),
        "gbt_used_sensors_count": len(used_feats),
        "permutation_top12": perm_rows[:12],
        "family_importance": {k: round(v, 5) for k, v in sorted(fam_totals.items(), key=lambda x: -x[1])},
        "real_failure_case": case,
    }
