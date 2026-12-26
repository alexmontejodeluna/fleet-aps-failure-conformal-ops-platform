"""Medallion SQLite warehouse ingestion for UCI #421 Scania APS Failure."""

from __future__ import annotations

import csv
import hashlib
import io
import sqlite3
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fleet_aps_ai.config import (
    EXPECTED_ZIP_BYTES,
    EXPECTED_ZIP_SHA256,
    RAW_ZIP_URL,
    SEED,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_uci421_zip(zip_path: Path, verify_hash: bool = True) -> tuple[int, str]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        urllib.request.urlretrieve(RAW_ZIP_URL, zip_path)
    sz = zip_path.stat().st_size
    sha = sha256_file(zip_path)
    if verify_hash:
        if sz != EXPECTED_ZIP_BYTES:
            raise ValueError(f"Zip byte size mismatch: {sz} != {EXPECTED_ZIP_BYTES}")
        if sha != EXPECTED_ZIP_SHA256:
            raise ValueError(f"Zip SHA-256 mismatch: {sha} != {EXPECTED_ZIP_SHA256}")
    return int(sz), sha


def _read_csv_from_zip(zf: zipfile.ZipFile, member: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    raw_lines = zf.read(member).decode("utf-8", errors="replace").splitlines()
    hdr_idx = next(i for i, l in enumerate(raw_lines[:40]) if l.startswith("class,"))
    reader = csv.reader(raw_lines[hdr_idx:])
    header = next(reader)
    feat_names = header[1:]
    n_f = len(feat_names)
    y_list: list[int] = []
    x_rows: list[list[float]] = []
    nan = float("nan")
    for r in reader:
        if not r or len(r) < n_f + 1:
            continue
        y_list.append(1 if r[0].strip() == "pos" else 0)
        vals = [nan if (v == "na" or v == "") else float(v) for v in r[1 : n_f + 1]]
        x_rows.append(vals)
    return feat_names, np.asarray(x_rows, dtype=np.float32), np.asarray(y_list, dtype=np.int32)


def _usage_quartile_labels(aa: np.ndarray, qs: tuple[float, float, float]) -> np.ndarray:
    q1, q2, q3 = qs
    out = np.empty(len(aa), dtype=object)
    out[aa <= q1] = "Q1_Light"
    out[(aa > q1) & (aa <= q2)] = "Q2_Medium"
    out[(aa > q2) & (aa <= q3)] = "Q3_Heavy"
    out[aa > q3] = "Q4_Extreme"
    return out


def _telemetry_regime_labels(n_miss: np.ndarray) -> np.ndarray:
    out = np.empty(len(n_miss), dtype=object)
    out[n_miss <= 5] = "Complete"
    out[(n_miss > 5) & (n_miss <= 25)] = "Moderate"
    out[n_miss > 25] = "Degraded"
    return out


@dataclass
class FleetAPSData:
    feature_names_169: list[str]
    core_indices: list[int]
    mnar_indices: list[int]
    mnar_names: list[str]
    X_169: np.ndarray
    X_core: np.ndarray
    X_mnar: np.ndarray
    y: np.ndarray
    split: np.ndarray  # 'train', 'cal', 'test'
    aa_000: np.ndarray
    n_missing: np.ndarray
    usage_quartile: np.ndarray
    telemetry_regime: np.ndarray
    train_medians: np.ndarray
    usage_cutoffs: tuple[float, float, float]
    sensor_audit: list[dict[str, Any]]
    sql_assertions: list[dict[str, Any]]
    raw_summary: dict[str, Any]
    zip_sha256: str
    zip_bytes: int


def build_warehouse(zip_path: Path, warehouse_path: Path, verify_hash: bool = True) -> FleetAPSData:
    zip_bytes, zip_sha = ensure_uci421_zip(zip_path, verify_hash=verify_hash)

    with zipfile.ZipFile(zip_path, "r") as zf:
        feat_names, X_tr_all, y_tr_all = _read_csv_from_zip(zf, "aps_failure_training_set.csv")
        feat_names_te, X_te, y_te = _read_csv_from_zip(zf, "aps_failure_test_set.csv")
    assert feat_names == feat_names_te, "Train/test feature schema mismatch"

    n_tr_all = len(y_tr_all)
    n_te = len(y_te)
    n_miss_tr_all = np.isnan(X_tr_all).sum(axis=0)
    total_miss_cells_tr = int(n_miss_tr_all.sum())

    # MNAR stats on official train set
    row_miss_tr = np.isnan(X_tr_all).sum(axis=1)
    row_miss_te = np.isnan(X_te).sum(axis=1)
    avg_miss_pos = float(row_miss_tr[y_tr_all == 1].mean())
    avg_miss_neg = float(row_miss_tr[y_tr_all == 0].mean())
    mnar_ratio = avg_miss_pos / max(avg_miss_neg, 1e-6)

    # Audit all 170 sensors strictly on official training set (60,000 rows)
    sensor_audit: list[dict[str, Any]] = []
    active_idx: list[int] = []
    core_idx_in_active: list[int] = []
    quarantined: list[str] = []
    high_miss_gt50: list[str] = []

    for j, name in enumerate(feat_names):
        col = X_tr_all[:, j]
        miss = int(n_miss_tr_all[j])
        miss_pct = 100.0 * miss / n_tr_all
        valid = col[~np.isnan(col)]
        n_uniq_sample = len(np.unique(valid[:5000])) if len(valid) else 0
        is_const = (len(valid) == 0) or (float(np.min(valid)) == float(np.max(valid)))
        miss_pos_rate = float(np.isnan(col[y_tr_all == 1]).mean())
        miss_neg_rate = float(np.isnan(col[y_tr_all == 0]).mean())
        miss_rr = miss_pos_rate / max(miss_neg_rate, 1e-4)

        if is_const:
            status = "QUARANTINED_CONSTANT"
            quarantined.append(name)
        elif miss_pct > 50.0:
            status = "HIGH_MISSING_GT50"
            high_miss_gt50.append(name)
            active_idx.append(j)
        else:
            status = "ACTIVE"
            if miss_pct <= 20.0:
                core_idx_in_active.append(len(active_idx))
            active_idx.append(j)

        sensor_audit.append(
            {
                "sensor": name,
                "family": name.split("_")[0],
                "missing_count": miss,
                "missing_pct": round(miss_pct, 2),
                "is_constant": bool(is_const),
                "status": status,
                "miss_pos_pct": round(100.0 * miss_pos_rate, 2),
                "miss_neg_pct": round(100.0 * miss_neg_rate, 2),
                "miss_risk_ratio": round(miss_rr, 2),
                "n_unique_sample": int(n_uniq_sample),
            }
        )

    # Combine official train+test vertically for unified split arrays
    X_all_raw = np.vstack([X_tr_all, X_te])[:, active_idx]
    y_all = np.concatenate([y_tr_all, y_te])
    n_miss_all = np.concatenate([row_miss_tr, row_miss_te]).astype(np.int32)
    feat_169 = [feat_names[j] for j in active_idx]

    # Stratified deterministic split of 60,000 official train -> 45,000 train + 15,000 cal
    rng = np.random.default_rng(SEED)
    pos_idx = np.flatnonzero(y_tr_all == 1)
    neg_idx = np.flatnonzero(y_tr_all == 0)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    n_cal_pos = len(pos_idx) // 4  # 250
    n_cal_neg = len(neg_idx) // 4  # 14,750
    cal_idx = np.concatenate([pos_idx[:n_cal_pos], neg_idx[:n_cal_neg]])
    split = np.full(n_tr_all + n_te, "train", dtype=object)
    split[cal_idx] = "cal"
    split[n_tr_all:] = "test"

    tr_mask = split == "train"
    # Impute missing values using TRAIN medians ONLY (zero leakage!)
    train_medians = np.nanmedian(X_all_raw[tr_mask], axis=0).astype(np.float32)
    train_medians = np.where(np.isnan(train_medians), 0.0, train_medians).astype(np.float32)

    # Select top-15 highest missingness sensors in active set for explicit MNAR matrix
    miss_rates_active = np.isnan(X_all_raw[tr_mask]).mean(axis=0)
    mnar_idx = [int(i) for i in np.argsort(-miss_rates_active)[:15]]
    mnar_flags = np.isnan(X_all_raw[:, mnar_idx]).astype(np.float32)
    mnar_names = [f"miss_{feat_169[i]}" for i in mnar_idx]

    X_169 = X_all_raw.copy()
    nan_pos = np.isnan(X_169)
    X_169[nan_pos] = np.take(train_medians, np.nonzero(nan_pos)[1])

    X_core = X_169[:, core_idx_in_active].copy()
    X_mnar = np.column_stack([X_169, n_miss_all.astype(np.float32), mnar_flags]).astype(np.float32)

    aa_idx = feat_169.index("aa_000")
    aa_000 = X_169[:, aa_idx].astype(np.float64)
    q1, q2, q3 = (float(v) for v in np.quantile(aa_000[tr_mask], [0.25, 0.50, 0.75]))
    usage_quartile = _usage_quartile_labels(aa_000, (q1, q2, q3))
    telemetry_regime = _telemetry_regime_labels(n_miss_all)

    # Persist Medallion SQLite warehouse
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    if warehouse_path.exists():
        warehouse_path.unlink()
    con = sqlite3.connect(warehouse_path)
    cur = con.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;

        CREATE TABLE bronze_dataset_summary (
            split_origin TEXT PRIMARY KEY,
            total_cycles INTEGER NOT NULL,
            pos_failures INTEGER NOT NULL,
            neg_healthy INTEGER NOT NULL,
            failure_rate_pct REAL NOT NULL,
            missing_cells INTEGER NOT NULL
        );

        CREATE TABLE silver_sensor_audit (
            sensor TEXT PRIMARY KEY,
            family TEXT NOT NULL,
            missing_count INTEGER NOT NULL,
            missing_pct REAL NOT NULL,
            is_constant INTEGER NOT NULL,
            status TEXT NOT NULL,
            miss_pos_pct REAL NOT NULL,
            miss_neg_pct REAL NOT NULL,
            miss_risk_ratio REAL NOT NULL
        );

        CREATE TABLE gold_fleet_cycles (
            cycle_id INTEGER PRIMARY KEY,
            split TEXT NOT NULL,
            y_aps_failure INTEGER NOT NULL,
            aa_000 REAL NOT NULL,
            n_missing_sensors INTEGER NOT NULL,
            usage_quartile TEXT NOT NULL,
            telemetry_regime TEXT NOT NULL
        );
        """
    )
    cur.executemany(
        "INSERT INTO bronze_dataset_summary VALUES (?,?,?,?,?,?)",
        [
            ("train_official", int(n_tr_all), int(y_tr_all.sum()), int((y_tr_all == 0).sum()), round(100.0 * float(y_tr_all.mean()), 3), total_miss_cells_tr),
            ("test_official", int(n_te), int(y_te.sum()), int((y_te == 0).sum()), round(100.0 * float(y_te.mean()), 3), int(np.isnan(X_te).sum())),
        ],
    )
    cur.executemany(
        "INSERT INTO silver_sensor_audit VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (s["sensor"], s["family"], s["missing_count"], s["missing_pct"], int(s["is_constant"]), s["status"], s["miss_pos_pct"], s["miss_neg_pct"], s["miss_risk_ratio"])
            for s in sensor_audit
        ],
    )
    cur.executemany(
        "INSERT INTO gold_fleet_cycles VALUES (?,?,?,?,?,?,?)",
        [
            (i + 1, str(split[i]), int(y_all[i]), float(aa_000[i]), int(n_miss_all[i]), str(usage_quartile[i]), str(telemetry_regime[i]))
            for i in range(len(y_all))
        ],
    )
    con.commit()

    # 8 mandatory SQL assertions
    a1 = cur.execute("SELECT SUM(total_cycles) FROM bronze_dataset_summary").fetchone()[0]
    a2_r, a2_p = cur.execute("SELECT total_cycles, pos_failures FROM bronze_dataset_summary WHERE split_origin='train_official'").fetchone()
    a3_r, a3_p = cur.execute("SELECT total_cycles, pos_failures FROM bronze_dataset_summary WHERE split_origin='test_official'").fetchone()
    a4 = cur.execute("SELECT COUNT(*) FROM silver_sensor_audit").fetchone()[0]
    a5 = cur.execute("SELECT status FROM silver_sensor_audit WHERE sensor='cd_000'").fetchone()[0]
    a6 = cur.execute("SELECT COUNT(*) FROM silver_sensor_audit WHERE status='HIGH_MISSING_GT50'").fetchone()[0]
    a7 = cur.execute("SELECT missing_cells FROM bronze_dataset_summary WHERE split_origin='train_official'").fetchone()[0]
    a8_cnt = cur.execute("SELECT COUNT(*) FROM gold_fleet_cycles").fetchone()[0]
    con.close()

    sql_assertions = [
        {"name": "bronze_total_cycles_76000", "value": int(a1), "passed": a1 == 76_000},
        {"name": "train_60000_pos_1000", "value": f"{a2_r} / {a2_p} pos", "passed": a2_r == 60_000 and a2_p == 1_000},
        {"name": "test_16000_pos_375", "value": f"{a3_r} / {a3_p} pos", "passed": a3_r == 16_000 and a3_p == 375},
        {"name": "silver_170_sensors_audited", "value": int(a4), "passed": a4 == 170},
        {"name": "constant_sensor_cd000_quarantined", "value": str(a5), "passed": a5 == "QUARANTINED_CONSTANT"},
        {"name": "eight_high_missing_gt50_flagged", "value": int(a6), "passed": a6 == 8},
        {"name": "train_missing_cells_850015", "value": int(a7), "passed": a7 == 850_015},
        {"name": "gold_76000_and_mnar_ratio_gt_2x", "value": f"{a8_cnt} rows / {mnar_ratio:.2f}x", "passed": a8_cnt == 76_000 and mnar_ratio > 2.0},
    ]
    failed = [x for x in sql_assertions if not x["passed"]]
    if failed:
        raise AssertionError(f"SQL assertions failed: {failed}")

    raw_summary = {
        "bronze_total_cycles": 76_000,
        "train_official_cycles": 60_000,
        "train_official_pos": 1_000,
        "train_official_pos_pct": round(100.0 * float(y_tr_all.mean()), 3),
        "test_official_cycles": 16_000,
        "test_official_pos": 375,
        "test_official_pos_pct": round(100.0 * float(y_te.mean()), 3),
        "prior_shift_rel_pct": round(100.0 * (float(y_te.mean()) - float(y_tr_all.mean())) / float(y_tr_all.mean()), 1),
        "total_sensors": 170,
        "active_sensors": len(feat_169),
        "core_sensors_le20_miss": len(core_idx_in_active),
        "quarantined_constant_sensors": quarantined,
        "high_missing_gt50_sensors": high_miss_gt50,
        "train_missing_cells": total_miss_cells_tr,
        "train_missing_pct": round(100.0 * total_miss_cells_tr / (n_tr_all * 170), 2),
        "avg_missing_per_truck_pos": round(avg_miss_pos, 2),
        "avg_missing_per_truck_neg": round(avg_miss_neg, 2),
        "mnar_missing_ratio": round(mnar_ratio, 2),
        "usage_cutoffs_aa000": [round(q1, 1), round(q2, 1), round(q3, 1)],
        "splits": {
            sp: {
                "rows": int((split == sp).sum()),
                "failures": int(y_all[split == sp].sum()),
                "failure_pct": round(100.0 * float(y_all[split == sp].mean()), 3),
            }
            for sp in ("train", "cal", "test")
        },
        "top12_missing_sensors": sorted(sensor_audit, key=lambda s: -s["missing_pct"])[:12],
        "zip_sha256": zip_sha,
        "zip_bytes": zip_bytes,
    }

    return FleetAPSData(
        feature_names_169=feat_169,
        core_indices=core_idx_in_active,
        mnar_indices=mnar_idx,
        mnar_names=mnar_names,
        X_169=X_169,
        X_core=X_core,
        X_mnar=X_mnar,
        y=y_all,
        split=split,
        aa_000=aa_000,
        n_missing=n_miss_all,
        usage_quartile=usage_quartile,
        telemetry_regime=telemetry_regime,
        train_medians=train_medians,
        usage_cutoffs=(q1, q2, q3),
        sensor_audit=sensor_audit,
        sql_assertions=sql_assertions,
        raw_summary=raw_summary,
        zip_sha256=zip_sha,
        zip_bytes=zip_bytes,
    )
