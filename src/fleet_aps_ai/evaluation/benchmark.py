"""6-model benchmark, 5-fold CV, CAN-bus blackout, conformal & Q1-Q3->Q4 shift."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from fleet_aps_ai.config import BAYES_THRESHOLD, CONFORMAL_ALPHA, HISTOGRAM_FAMILIES, SEED
from fleet_aps_ai.data.ingest import FleetAPSData
from fleet_aps_ai.models.calibration import (
    IsotonicPAVACalibrator,
    PlattCalibrator,
    binary_metrics,
    reliability_bins,
)
from fleet_aps_ai.models.conformal import SplitConformalClassifier
from fleet_aps_ai.models.gbt import FastBinnedGBTClassifier
from fleet_aps_ai.models.logistic import IRLSLogisticRegression
from fleet_aps_ai.models.preprocessing import LogRobustScaler


@dataclass
class FittedFleetBundle:
    scaler_169: LogRobustScaler
    irls_169: IRLSLogisticRegression
    gbt_169: FastBinnedGBTClassifier
    platt_gbt: PlattCalibrator
    pava_gbt: IsotonicPAVACalibrator
    conf_marginal: SplitConformalClassifier
    conf_mondrian: SplitConformalClassifier
    p_cal_gbt_platt: np.ndarray
    p_test_irls_169: np.ndarray
    p_test_gbt_raw: np.ndarray
    p_test_gbt_platt: np.ndarray
    p_test_gbt_pava: np.ndarray
    p_test_mnar_platt: np.ndarray
    results: dict[str, Any]


def run_benchmark(data: FleetAPSData) -> FittedFleetBundle:
    tr = data.split == "train"
    ca = data.split == "cal"
    te = data.split == "test"

    y_tr, y_ca, y_te = data.y[tr], data.y[ca], data.y[te]

    # 1. Single usage-counter baseline (aa_000)
    sc_aa = LogRobustScaler().fit(data.aa_000[tr, None])
    m_aa = IRLSLogisticRegression(l2=2.0).fit(sc_aa.transform(data.aa_000[tr, None]), y_tr)
    p_aa_te = m_aa.predict_proba(sc_aa.transform(data.aa_000[te, None]))

    # 2. Core reliable sensors (<=20% missing) IRLS
    sc_core = LogRobustScaler().fit(data.X_core[tr])
    m_core = IRLSLogisticRegression(l2=5.0).fit(sc_core.transform(data.X_core[tr]), y_tr)
    pl_core = PlattCalibrator().fit(m_core.predict_proba(sc_core.transform(data.X_core[ca])), y_ca)
    p_core_te = pl_core.transform(m_core.predict_proba(sc_core.transform(data.X_core[te])))

    # 3. Full 169 clean active sensors IRLS
    sc_169 = LogRobustScaler().fit(data.X_169[tr])
    X_tr_z = sc_169.transform(data.X_169[tr])
    X_ca_z = sc_169.transform(data.X_169[ca])
    X_te_z = sc_169.transform(data.X_169[te])
    irls_169 = IRLSLogisticRegression(l2=5.0).fit(X_tr_z, y_tr)
    pl_irls = PlattCalibrator().fit(irls_169.predict_proba(X_ca_z), y_ca)
    p_irls_te = pl_irls.transform(irls_169.predict_proba(X_te_z))

    # 4. Full 169 clean GBT (fast binned pure NumPy) + Platt + PAVA
    gbt_169 = FastBinnedGBTClassifier(
        n_estimators=55, learning_rate=0.09, max_depth=3, n_bins=32, min_samples_leaf=80, reg_lambda=5.0, subsample=0.30, seed=SEED
    ).fit(data.X_169[tr], y_tr)
    p_gbt_ca_raw = gbt_169.predict_proba(data.X_169[ca])
    p_gbt_te_raw = gbt_169.predict_proba(data.X_169[te])
    platt_gbt = PlattCalibrator().fit(p_gbt_ca_raw, y_ca)
    pava_gbt = IsotonicPAVACalibrator(n_quantiles=100).fit(p_gbt_ca_raw, y_ca)
    p_gbt_ca_platt = platt_gbt.transform(p_gbt_ca_raw)
    p_gbt_te_platt = platt_gbt.transform(p_gbt_te_raw)
    p_gbt_te_pava = pava_gbt.transform(p_gbt_te_raw)

    # 5. MNAR-augmented GBT (adds n_missing + top-15 missingness indicators)
    gbt_mnar = FastBinnedGBTClassifier(
        n_estimators=55, learning_rate=0.09, max_depth=3, n_bins=32, min_samples_leaf=80, reg_lambda=5.0, subsample=0.30, seed=SEED
    ).fit(data.X_mnar[tr], y_tr)
    pl_mnar = PlattCalibrator().fit(gbt_mnar.predict_proba(data.X_mnar[ca]), y_ca)
    p_mnar_te = pl_mnar.transform(gbt_mnar.predict_proba(data.X_mnar[te]))

    # 6. CAN-bus blackout stress test: mask aa_000 + top histogram family ('cn') to train median
    X_blk_te = data.X_169[te].copy()
    masked_cols = [j for j, name in enumerate(data.feature_names_169) if name == "aa_000" or name.startswith("cn_")]
    for j in masked_cols:
        X_blk_te[:, j] = data.train_medians[j]
    p_blk_te = platt_gbt.transform(gbt_169.predict_proba(X_blk_te))

    # Conformal (alpha=0.05 -> 95% target)
    conf_m = SplitConformalClassifier(alpha=CONFORMAL_ALPHA, mondrian=False).fit(p_gbt_ca_platt, y_ca)
    conf_d = SplitConformalClassifier(alpha=CONFORMAL_ALPHA, mondrian=True).fit(p_gbt_ca_platt, y_ca)

    # 5-fold stratified CV on official 60,000 train set (IRLS vs GBT)
    tr_all_idx = np.flatnonzero(data.split != "test")
    y_all_tr = data.y[tr_all_idx]
    rng = np.random.default_rng(SEED)
    pos_i = tr_all_idx[y_all_tr == 1].copy()
    neg_i = tr_all_idx[y_all_tr == 0].copy()
    rng.shuffle(pos_i)
    rng.shuffle(neg_i)
    pos_folds = np.array_split(pos_i, 5)
    neg_folds = np.array_split(neg_i, 5)

    cv_irls_roc, cv_irls_pr, cv_gbt_roc, cv_gbt_pr = [], [], [], []
    cv_rows = []
    for k in range(5):
        val_idx = np.concatenate([pos_folds[k], neg_folds[k]])
        val_mask = np.zeros(len(data.y), dtype=bool)
        val_mask[val_idx] = True
        fit_mask = (data.split != "test") & (~val_mask)

        sc_f = LogRobustScaler().fit(data.X_169[fit_mask])
        ir_f = IRLSLogisticRegression(l2=5.0).fit(sc_f.transform(data.X_169[fit_mask]), data.y[fit_mask])
        pi = ir_f.predict_proba(sc_f.transform(data.X_169[val_mask]))
        mi = binary_metrics(data.y[val_mask], pi, threshold=BAYES_THRESHOLD)

        gb_f = FastBinnedGBTClassifier(
            n_estimators=40, learning_rate=0.10, max_depth=3, n_bins=28, min_samples_leaf=80, reg_lambda=5.0, subsample=0.25, seed=SEED + k
        ).fit(data.X_169[fit_mask], data.y[fit_mask])
        pg = gb_f.predict_proba(data.X_169[val_mask])
        mg = binary_metrics(data.y[val_mask], pg, threshold=BAYES_THRESHOLD)

        cv_irls_roc.append(mi["roc_auc"])
        cv_irls_pr.append(mi["pr_auc"])
        cv_gbt_roc.append(mg["roc_auc"])
        cv_gbt_pr.append(mg["pr_auc"])
        cv_rows.append({"fold": k + 1, "irls_roc": mi["roc_auc"], "irls_pr": mi["pr_auc"], "gbt_roc": mg["roc_auc"], "gbt_pr": mg["pr_auc"]})

    # Domain shift: Train on Q1-Q3 (light/heavy) -> Evaluate on Q4 Extreme heavy-duty
    q13_tr = (data.split == "train") & (data.usage_quartile != "Q4_Extreme")
    q13_ca = (data.split == "cal") & (data.usage_quartile != "Q4_Extreme")
    q4_ca = (data.split == "cal") & (data.usage_quartile == "Q4_Extreme")
    q4_te = (data.split == "test") & (data.usage_quartile == "Q4_Extreme")
    q13_te = (data.split == "test") & (data.usage_quartile != "Q4_Extreme")

    g_q = FastBinnedGBTClassifier(
        n_estimators=45, learning_rate=0.10, max_depth=3, n_bins=30, min_samples_leaf=80, reg_lambda=5.0, subsample=0.30, seed=SEED
    ).fit(data.X_169[q13_tr], data.y[q13_tr])
    p_q4_raw = g_q.predict_proba(data.X_169[q4_te])
    pl_q4 = PlattCalibrator().fit(g_q.predict_proba(data.X_169[q4_ca]), data.y[q4_ca])
    p_q4_platt = pl_q4.transform(p_q4_raw)
    pl_q13 = PlattCalibrator().fit(g_q.predict_proba(data.X_169[q13_ca]), data.y[q13_ca])
    p_q13_te = pl_q13.transform(g_q.predict_proba(data.X_169[q13_te]))

    mq13 = binary_metrics(data.y[q13_te], p_q13_te, threshold=BAYES_THRESHOLD)
    mq4_raw = binary_metrics(data.y[q4_te], p_q4_raw, threshold=BAYES_THRESHOLD)
    mq4_pl = binary_metrics(data.y[q4_te], p_q4_platt, threshold=BAYES_THRESHOLD)
    q4_ece_change_pct = round(100.0 * (mq4_raw["ece"] - mq4_pl["ece"]) / max(mq4_raw["ece"], 1e-6), 1)

    m_aa_res = binary_metrics(y_te, p_aa_te, threshold=BAYES_THRESHOLD)
    m_core_res = binary_metrics(y_te, p_core_te, threshold=BAYES_THRESHOLD)
    m_irls_res = binary_metrics(y_te, p_irls_te, threshold=BAYES_THRESHOLD)
    m_gbt_raw = binary_metrics(y_te, p_gbt_te_raw, threshold=BAYES_THRESHOLD)
    m_gbt_pl = binary_metrics(y_te, p_gbt_te_platt, threshold=BAYES_THRESHOLD)
    m_gbt_pv = binary_metrics(y_te, p_gbt_te_pava, threshold=BAYES_THRESHOLD)
    m_mnar = binary_metrics(y_te, p_mnar_te, threshold=BAYES_THRESHOLD)
    m_blk = binary_metrics(y_te, p_blk_te, threshold=BAYES_THRESHOLD)

    conformal_by_regime = {}
    for reg in ("Complete", "Moderate", "Degraded"):
        rm = data.telemetry_regime[te] == reg
        if int(rm.sum()) > 0:
            conformal_by_regime[reg] = conf_d.evaluate(p_gbt_te_platt[rm], y_te[rm])

    results = {
        "models": {
            "usage_counter_aa000_baseline": m_aa_res,
            "core_reliable_sensors_irls": m_core_res,
            "full_169_clean_irls": m_irls_res,
            "full_169_clean_gbt_raw": m_gbt_raw,
            "full_169_clean_gbt_platt": m_gbt_pl,
            "full_169_clean_gbt_pava": m_gbt_pv,
            "mnar_augmented_gbt_platt": m_mnar,
            "blackout_stress_gbt": m_blk,
        },
        "mnar_audit": {
            "clean_gbt_roc": m_gbt_pl["roc_auc"],
            "clean_gbt_pr": m_gbt_pl["pr_auc"],
            "mnar_gbt_roc": m_mnar["roc_auc"],
            "mnar_gbt_pr": m_mnar["pr_auc"],
            "roc_delta_mnar_vs_clean": round(m_mnar["roc_auc"] - m_gbt_pl["roc_auc"], 4),
            "pr_delta_mnar_vs_clean": round(m_mnar["pr_auc"] - m_gbt_pl["pr_auc"], 4),
            "blackout_masked_sensors": len(masked_cols),
            "blackout_roc_drop": round(m_gbt_pl["roc_auc"] - m_blk["roc_auc"], 4),
            "avg_missing_pos": data.raw_summary["avg_missing_per_truck_pos"],
            "avg_missing_neg": data.raw_summary["avg_missing_per_truck_neg"],
            "mnar_missing_ratio": data.raw_summary["mnar_missing_ratio"],
        },
        "cv_5fold": {
            "folds": cv_rows,
            "irls_roc_mean": round(float(np.mean(cv_irls_roc)), 4),
            "irls_roc_std": round(float(np.std(cv_irls_roc)), 4),
            "irls_pr_mean": round(float(np.mean(cv_irls_pr)), 4),
            "gbt_roc_mean": round(float(np.mean(cv_gbt_roc)), 4),
            "gbt_roc_std": round(float(np.std(cv_gbt_roc)), 4),
            "gbt_pr_mean": round(float(np.mean(cv_gbt_pr)), 4),
        },
        "calibration_curves": {
            "raw": reliability_bins(y_te, p_gbt_te_raw, 10),
            "platt": reliability_bins(y_te, p_gbt_te_platt, 10),
            "pava": reliability_bins(y_te, p_gbt_te_pava, 10),
        },
        "conformal": {
            "marginal": conf_m.evaluate(p_gbt_te_platt, y_te),
            "mondrian": conf_d.evaluate(p_gbt_te_platt, y_te),
            "by_telemetry_regime": conformal_by_regime,
        },
        "domain_shift_q4": {
            "q13_test": mq13,
            "q4_raw": mq4_raw,
            "q4_platt": mq4_pl,
            "q4_test_rows": int(q4_te.sum()),
            "q4_failure_pct": round(100.0 * float(y_te[data.usage_quartile[te] == "Q4_Extreme"].mean()), 3),
            "q13_failure_pct": round(100.0 * float(y_te[data.usage_quartile[te] != "Q4_Extreme"].mean()), 3),
            "q4_platt_ece_change_pct": q4_ece_change_pct,
        },
    }

    return FittedFleetBundle(
        scaler_169=sc_169,
        irls_169=irls_169,
        gbt_169=gbt_169,
        platt_gbt=platt_gbt,
        pava_gbt=pava_gbt,
        conf_marginal=conf_m,
        conf_mondrian=conf_d,
        p_cal_gbt_platt=p_gbt_ca_platt,
        p_test_irls_169=p_irls_te,
        p_test_gbt_raw=p_gbt_te_raw,
        p_test_gbt_platt=p_gbt_te_platt,
        p_test_gbt_pava=p_gbt_te_pava,
        p_test_mnar_platt=p_mnar_te,
        results=results,
    )
