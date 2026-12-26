"""End-to-end reproducible runner for fleet-aps-failure-conformal-ops-platform."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fleet_aps_ai.config import (
    ASSETS_DIR,
    DATA_RAW_DIR,
    DATASET_DOI,
    DATASET_NAME,
    DOCS_DIR,
    DOSSIER_FILENAME,
    EXAMPLES_DIR,
    LEDGER_FILENAME,
    METRICS_FILENAME,
    RAW_ZIP_NAME,
    RESULTS_DIR,
    STUDIO_FILENAME,
    WAREHOUSE_FILENAME,
)
from fleet_aps_ai.data.ingest import build_warehouse
from fleet_aps_ai.evaluation.benchmark import run_benchmark
from fleet_aps_ai.evaluation.explain import run_explainability
from fleet_aps_ai.evaluation.fleet_economics import run_fleet_economics
from fleet_aps_ai.evaluation.fleet_equity import run_fleet_equity
from fleet_aps_ai.governance.dossier import write_dossier
from fleet_aps_ai.governance.ledger import AuditLedger
from fleet_aps_ai.reporting.charts import generate_all_charts
from fleet_aps_ai.web.studio_builder import build_studio_html


def _write_csvs(metrics: dict[str, Any], results_dir: Path) -> None:
    lines = ["model,roc_auc,pr_auc,brier,ece,tpr,fpr,f1"]
    for name, r in metrics["benchmark"]["models"].items():
        lines.append(f"{name},{r['roc_auc']},{r['pr_auc']},{r['brier']},{r['ece']},{r['tpr']},{r['fpr']},{r['f1']}")
    (results_dir / "model_benchmark_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    qlines = ["quartile,test_trucks,failure_pct,raw_fpr_pct,mit_fpr_pct,raw_tpr_pct,mit_tpr_pct,cost_per_truck_eur"]
    for q in metrics["equity"]["by_usage_quartile"]:
        qlines.append(f"{q['quartile']},{q['test_trucks']},{q['failure_pct']},{q['raw_fpr_pct']},{q['mit_fpr_pct']},{q['raw_tpr_pct']},{q['mit_tpr_pct']},{q['cost_per_truck_eur']}")
    (results_dir / "fleet_equity_summary.csv").write_text("\n".join(qlines) + "\n", encoding="utf-8")


def run_pipeline(root: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    base = Path.cwd() if root is None else Path(root)
    results_dir = base / RESULTS_DIR
    assets_dir = base / ASSETS_DIR
    docs_dir = base / DOCS_DIR
    ex_dir = base / EXAMPLES_DIR
    for d in (results_dir, assets_dir, docs_dir, ex_dir):
        d.mkdir(parents=True, exist_ok=True)

    ledger = AuditLedger(results_dir / LEDGER_FILENAME)
    ledger.reset()
    ledger.append("init", "pipeline_started", {"dataset": DATASET_NAME, "doi": DATASET_DOI})

    data = build_warehouse(base / DATA_RAW_DIR / RAW_ZIP_NAME, results_dir / WAREHOUSE_FILENAME, verify_hash=True)
    ledger.append("warehouse", "uci421_verified", {"sha256": data.zip_sha256, "bytes": data.zip_bytes})
    for a in data.sql_assertions:
        ledger.append("sql_assertion", a["name"], {"value": a["value"], "passed": a["passed"]})
    for s in data.raw_summary["top12_missing_sensors"]:
        ledger.append("sensor_audit", s["sensor"], {"missing_pct": s["missing_pct"], "risk_ratio": s["miss_risk_ratio"]})

    bundle = run_benchmark(data)
    for k, v in bundle.results["models"].items():
        ledger.append("model", k, {"roc_auc": v["roc_auc"], "pr_auc": v["pr_auc"], "ece": v["ece"]})
    for f in bundle.results["cv_5fold"]["folds"]:
        ledger.append("cv_fold", f"fold_{f['fold']}", f)
    ledger.append("mnar_audit", "summary", bundle.results["mnar_audit"])
    ledger.append("domain_shift", "q13_to_q4", {"q4_roc": bundle.results["domain_shift_q4"]["q4_platt"]["roc_auc"], "ece_change_pct": bundle.results["domain_shift_q4"]["q4_platt_ece_change_pct"]})
    ledger.append("conformal", "marginal", bundle.results["conformal"]["marginal"])
    ledger.append("conformal", "mondrian", bundle.results["conformal"]["mondrian"])

    economics = run_fleet_economics(data.y[data.split == "test"], bundle)
    for k, v in economics["policies"].items():
        ledger.append("economics", k, {"total_cost_eur": v["total_cost_eur"], "catch_rate_pct": v["catch_rate_pct"]})

    equity = run_fleet_equity(data, bundle)
    for q in equity["by_usage_quartile"]:
        ledger.append("equity_quartile", q["quartile"], {"raw_fpr": q["raw_fpr_pct"], "mit_fpr": q["mit_fpr_pct"]})
    for r in equity["by_telemetry_regime"]:
        ledger.append("equity_regime", r["regime"], {"fpr": r["fpr_pct"], "tpr": r["tpr_pct"]})

    explain = run_explainability(data, bundle)
    for i, item in enumerate(explain["permutation_top12"], start=1):
        ledger.append("explain_perm", f"rank_{i}_{item['sensor']}", {"drop": item["roc_auc_drop"]})
    ledger.append("explain_case", "real_aps_failure", {"aa_000": explain["real_failure_case"]["aa_000"], "prob": explain["real_failure_case"]["gbt_platt_prob"]})

    elapsed = round(time.perf_counter() - t0, 2)
    ledger.append("complete", "pipeline_finished", {"elapsed_seconds": elapsed})
    led_status = ledger.verify()

    serving = {
        "feature_names_169": data.feature_names_169,
        "train_medians": [float(v) for v in data.train_medians],
        "scaler": bundle.scaler_169.to_dict(),
        "irls": bundle.irls_169.to_dict(),
        "conformal_mondrian": {"alpha": bundle.conf_mondrian.alpha, "q0": bundle.conf_mondrian.q0_, "q1": bundle.conf_mondrian.q1_},
        "equal_fpr_thresholds": {q["quartile"]: q["equal_fpr_threshold"] for q in equity["by_usage_quartile"]},
        "usage_cutoffs_aa000": list(data.usage_cutoffs),
    }
    (results_dir / "serving_model.json").write_text(json.dumps(serving, ensure_ascii=False), encoding="utf-8")

    metrics: dict[str, Any] = {
        "platform": "fleet-aps-failure-conformal-ops-platform",
        "version": "1.0.0",
        "author": "Alejandro Montejo de Luna",
        "dataset_name": DATASET_NAME,
        "dataset_doi": DATASET_DOI,
        "synthetic_rows": 0,
        "elapsed_seconds": elapsed,
        "dataset": data.raw_summary,
        "sql_assertions": data.sql_assertions,
        "benchmark": bundle.results,
        "economics": economics,
        "equity": equity,
        "explainability": explain,
        "ledger": led_status,
        "charts": [],
    }
    metrics["charts"] = generate_all_charts(metrics, assets_dir)
    (results_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csvs(metrics, results_dir)
    write_dossier(metrics, results_dir / DOSSIER_FILENAME)
    build_studio_html(metrics, docs_dir / STUDIO_FILENAME)

    case = explain["real_failure_case"]
    (ex_dir / "sample_aps_failure_truck.json").write_text(
        json.dumps({"note": "Real UCI #421 test APS failure (y=1).", "usage_quartile": case["usage_quartile"], "features": case["features"]}, indent=2),
        encoding="utf-8",
    )
    return metrics
