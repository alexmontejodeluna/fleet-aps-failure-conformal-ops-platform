"""CLI entrypoint (fleet-ai) with 8 subcommands."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from fleet_aps_ai.config import LEDGER_FILENAME, METRICS_FILENAME, RESULTS_DIR
from fleet_aps_ai.governance.ledger import AuditLedger
from fleet_aps_ai.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="fleet-ai", description="Fleet APS Failure Conformal Ops CLI (UCI #421)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    sub.add_parser("verify-saved")
    sub.add_parser("summary")
    sub.add_parser("mnar")
    sub.add_parser("shift")
    sub.add_parser("equity")
    sub.add_parser("economics")
    ps = sub.add_parser("score")
    ps.add_argument("json_path", type=Path)
    args = parser.parse_args()
    root = Path.cwd()

    if args.cmd == "run":
        m = run_pipeline(root)
        g = m["benchmark"]["models"]["full_169_clean_gbt_platt"]
        print(json.dumps({"status": "ok", "cycles": m["dataset"]["bronze_total_cycles"], "gbt_roc": g["roc_auc"], "gbt_pr": g["pr_auc"], "ledger_rows": m["ledger"]["rows"], "ledger_valid": m["ledger"]["valid"], "elapsed_seconds": m["elapsed_seconds"]}, indent=2))
        return

    m = json.loads((root / RESULTS_DIR / METRICS_FILENAME).read_text(encoding="utf-8"))
    if args.cmd == "verify-saved":
        led = AuditLedger(root / RESULTS_DIR / LEDGER_FILENAME).verify()
        assert m["synthetic_rows"] == 0 and m["dataset"]["bronze_total_cycles"] == 76_000
        assert all(a["passed"] for a in m["sql_assertions"])
        assert led["valid"] and led["rows"] >= 60
        for ch in m["charts"]:
            assert (root / "assets" / ch).exists()
        assert (root / "docs" / "index.html").exists()
        print(json.dumps({"verified": True, "cycles": 76_000, "ledger": led}, indent=2))
    elif args.cmd == "summary":
        print(json.dumps({"gbt_platt": m["benchmark"]["models"]["full_169_clean_gbt_platt"], "mondrian": m["benchmark"]["conformal"]["mondrian"]}, indent=2))
    elif args.cmd == "mnar":
        print(json.dumps(m["benchmark"]["mnar_audit"], indent=2))
    elif args.cmd == "shift":
        print(json.dumps(m["benchmark"]["domain_shift_q4"], indent=2))
    elif args.cmd == "equity":
        print(json.dumps(m["equity"], indent=2))
    elif args.cmd == "economics":
        print(json.dumps(m["economics"], indent=2))
    elif args.cmd == "score":
        art = json.loads((root / RESULTS_DIR / "serving_model.json").read_text(encoding="utf-8"))
        feats = json.loads(args.json_path.read_text(encoding="utf-8"))["features"]
        x = np.asarray([float(feats.get(n, art["train_medians"][i])) for i, n in enumerate(art["feature_names_169"])], dtype=np.float64)
        slog = np.sign(x) * np.log1p(np.abs(x))
        z = np.clip((slog - np.asarray(art["scaler"]["median"])) / np.asarray(art["scaler"]["scale"]), -float(art["scaler"]["clip"]), float(art["scaler"]["clip"]))
        logit = float(art["irls"]["intercept"] + z @ np.asarray(art["irls"]["coef"]))
        p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, logit))))
        print(json.dumps({"failure_prob": round(p, 4), "log_odds": round(logit, 4)}, indent=2))


if __name__ == "__main__":
    main()
