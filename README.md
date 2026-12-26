# Fleet APS Failure Conformal Ops Platform

[![Tests](https://github.com/alexmontejodeluna/fleet-aps-failure-conformal-ops-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/fleet-aps-failure-conformal-ops-platform/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![Dataset: UCI #421](https://img.shields.io/badge/Dataset-UCI%20%23421%20(76k%20real%20cycles)-0D9488.svg)](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)

Industrial predictive maintenance, **170-sensor MNAR missingness auditing**, **official IDA 2016 `50:1` asymmetric cost optimization**, **class-conditional Mondrian conformal prediction (`95%`)**, **`Q1–Q3 → Q4 Extreme` usage shift analysis**, and **ISO 55000 governance** built entirely on **76,000 real heavy-duty Scania truck cycles** (`UCI #421`, **0 synthetic rows**).

- **Live interactive offline Studio (ES, 7 tabs):** https://alexmontejodeluna.github.io/fleet-aps-failure-conformal-ops-platform/
- **Author:** Alejandro Montejo de Luna
- **16h Spanish Teaching Guide:** [docs/guia_docente_16h.md](docs/guia_docente_16h.md)
- **Medallion Architecture:** [docs/arquitectura_medallion_flota.md](docs/arquitectura_medallion_flota.md)
- **Industrial AI Rubric:** [docs/rubrica_mantenimiento_ia.md](docs/rubrica_mantenimiento_ia.md)
- **ISO 55000 Governance Dossier:** [results/iso55000_industrial_ai_dossier.md](results/iso55000_industrial_ai_dossier.md)

> **Honest Scope & Caveats:**
> - All **76,000** truck operating cycles (`60,000` train / `16,000` official test) are real anonymized Scania measurements from **UCI #421** (`DOI: 10.24432/C51S51`, CC BY 4.0); **0 synthetic rows** are injected. Because Scania anonymized sensor names (`aa_000`..`eg_000`), physical fault-mode names are intentionally not invented.
> - **FP (`€10`)** and **FN (`€500`)** follow the **official IDA 2016 Industrial Challenge cost matrix (`50:1`)**. The optional `Remote Diagnostics HITL` tier (`€2.50/truck`, `75%` catch / `15%` FP confirmation) is an **illustrative planning parameter** for teaching and triage simulation.
> - The raw `56.6 MB` UCI zip archive and rebuilt SQLite warehouse are excluded from Git (`.gitignore`) to keep the repository lean; `fleet-ai run` downloads the archive automatically and verifies its SHA-256 (`5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89`).

---

## Key Verified Findings (`results/metrics.json`, `0` synthetic rows)

1. **Classic industrial parsimony win (pure NumPy `IRLS L2` vs `GBT`):**
   - On the official `16,000`-truck holdout (`375` failures), damped `IRLS L2` on all `169` active sensors reaches **`0.9925` ROC-AUC / `0.8690` PR-AUC / `0.0071` Brier / `0.0019` ECE** — beating `GBT + Platt` (`0.9935` ROC / `0.8345` PR / `0.0086` Brier / `0.0036` ECE) on **PR-AUC (`+0.0345`)**, calibration, and **5-fold stratified CV** (`n=60,000`: `IRLS 0.9868 ± 0.0048` ROC / `0.8203` PR vs `GBT 0.9860 ± 0.0035` ROC / `0.7498` PR).
2. **Real `2.10×` MNAR missingness signature across `850,015` missing train cells (`8.33%`):**
   - Failing trucks average **`29.15`** missing sensors vs **`13.91`** for healthy trucks. `1` constant sensor (`cd_000`) is quarantined and `8` sensors with `>50%` missingness (`ab_000`, `bm_000`, `bn_000`, `bo_000`, `bp_000`, `bq_000`, `br_000`, `cr_000`) are explicitly flagged.
   - Adding explicit missingness indicators (`MNAR+169`) keeps test ROC flat (`0.9935`, `ΔPR −0.0008`), proving `GBT` already exploits missingness patterns implicitly through median-imputed tails. Masking `11` CAN-Bus counters (`aa_000 + cn_*`) trims ROC by only `−0.0022` (`0.9913`) but drops PR-AUC from `0.8345 → 0.7676`.
3. **Official `50:1` IDA 2016 cost optimization beats the `0.50` threshold trap:**
   - Default `GBT` threshold `0.50` misses `136/375` failures (`€68,490` total, `63.73%` catch).
   - Bayes-optimal thresholding (`p* = 10 / 510 = 0.0196`) cuts official test cost to **`€13,260`** (`GBT`, `95.73%` catch, `−92.93%` vs `€187,500` no maintenance) and **`€15,080`** (`IRLS`, `94.93%` catch). Because the official test prevalence shifts **`+40.6%`** (`1.667% → 2.344%`), sweeping down to `t=0.005` reaches `€11,220` (`98.67%` catch) in the post-hoc diagnostic curve.
4. **Marginal conformal prediction collapses on the minority failure class (`1.60%` coverage):**
   - At `α=0.05` (target `95%`), Marginal Split Conformal satisfies `94.61%` overall (`96.84%` on `y=0`) while covering only **`1.60%`** of actual APS failures (`5.27%` empty sets).
   - Class-conditional **Mondrian Conformal** restores **`95.39%` (`y=0`) / `96.00%` (`y=1`)** (`95.41%` overall, `1.01%` empty sets, `€13,150` cost). *Honest note:* because `q0 = 0.0085` and `q1 = 0.9839` (`1 − q1 = 0.0161 > q0`), the probability gap produces `1.01%` empty sets instead of `{0,1}` HITL abstentions (`0.00%`).
5. **Real usage-quartile shift (`Q1–Q3 → Q4 Extreme`) & operational fairness:**
   - `Q4_Extreme` (`4,053` test trucks) concentrates **`9.104%`** failure prevalence vs **`0.050%`** in `Q1–Q3` (`182×` ratio). Applying local Platt recalibration on `Q4` preserves `ROC 0.8632` while cutting **ECE by `−74.0%` (`0.0904 → 0.0235`)** and Brier `0.0907 → 0.0694`.
   - Under a global Bayes threshold, `ΔFPR` across usage quartiles hits **`14.14 pp` (`FAIL`)** (`Q4` absorbs `14.14%` FPR vs `0.0%–0.08%` in `Q1–Q3`). Equal-FPR threshold calibration (cal target `3.57%`) reduces `ΔFPR` to **`0.13 pp` (`PASS`)**, trading `Q4` recall down from `96.75% → 81.30%` — an explicit safety-vs-workload governance choice.

---

## Visual Summary (180 dpi × 4 Panels Each)

![Cost Matrix 50:1, MNAR Audit & CAN-Bus Blackout Stress](assets/fleet_aps_cost_and_mnar.png)

![Calibration, Mondrian Conformal 95%, Q4 Shift & 5-Fold CV](assets/fleet_conformal_and_shift.png)

![Usage-Quartile Equity, Telemetry Integrity & Explainability](assets/fleet_equity_and_explain.png)

---

## Benchmark Summary (Official Test Set: `16,000` trucks, `375` failures)

| Model | ROC-AUC | PR-AUC | Brier | ECE | TPR | FPR | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `usage_counter_aa000_baseline` | 0.9751 | 0.5499 | 0.0146 | 0.0051 | 95.20% | 8.48% | 0.3471 |
| `core_reliable_sensors_irls` (`≤20%` miss, `145` sensors) | 0.9917 | 0.8661 | 0.0073 | 0.0022 | 95.47% | 3.46% | 0.5620 |
| **`full_169_clean_irls`** (`169` active sensors) | **0.9925** | **0.8690** | **0.0071** | **0.0019** | 94.93% | 3.57% | 0.5524 |
| `full_169_clean_gbt_raw` | 0.9935 | 0.8345 | 0.0091 | 0.0051 | 97.07% | 4.19% | 0.5226 |
| **`full_169_clean_gbt_platt`** | **0.9935** | **0.8345** | **0.0086** | **0.0036** | 95.73% | 3.37% | **0.5698** |
| `full_169_clean_gbt_pava` | 0.9934 | 0.8336 | 0.0087 | 0.0044 | 96.53% | 3.74% | 0.5477 |
| `mnar_augmented_gbt_platt` (`169 + missing flags`) | 0.9935 | 0.8337 | 0.0086 | 0.0035 | 95.47% | 3.43% | 0.5642 |
| `blackout_stress_gbt` (`11` CAN counters masked) | 0.9913 | 0.7676 | 0.0129 | 0.0122 | 91.73% | 2.56% | 0.6148 |

### Official IDA 2016 Cost Policies (`FP = €10`, `FN = €500`, `50:1`)

| Policy | Total Cost (€) | Failure Catch (%) | Missed FN | False FP | Savings vs None |
|---|---:|---:|---:|---:|---:|
| `no_maintenance` | €187,500 | 0.00% | 375 | 0 | 0.00% |
| `check_all_trucks` | €156,250 | 100.00% | 0 | 15,625 | 16.67% |
| `gbt_thr_050` | €68,490 | 63.73% | 136 | 49 | 63.47% |
| `irls_bayes_optimal` (`p*=0.0196`) | €15,080 | 94.93% | 19 | 558 | 91.96% |
| `gbt_bayes_optimal` (`p*=0.0196`) | €13,260 | 95.73% | 16 | 526 | 92.93% |
| **`mondrian_hitl`** (`0` HITL triggers) | **€13,150** | **96.00%** | **15** | **565** | **92.99%** |

### Telemetry Integrity Regimes (Mondrian `α=0.05` & Operating Metrics)

| Regime | Test Trucks | Failure Rate | ROC-AUC | TPR | FPR | Mondrian `y=0` / `y=1` | Empty Sets | Cost/Truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Complete` | 1,287 | 5.361% | 0.9778 | 97.10% | 14.94% | 78.33% / 97.10% | 5.59% | €2.19 |
| `Moderate` | 13,226 | 0.900% | 0.9962 | 89.92% | 1.01% | 98.50% / 90.76% | 0.39% | €0.55 |
| `Degraded` | 1,487 | 12.576% | 0.9773 | 98.93% | 16.31% | 80.08% / 98.93% | 2.62% | €2.10 |

### Real Failure Case Explanation (`test_row_index=13270`, `Q4_Extreme`, `40` missing sensors)

- `aa_000 = 1,743,080`, `GBT+Platt P = 85.89%`, `IRLS P = 65.83%` (`intercept = -7.9524`).
- Strongest exact additive log-odds drivers: `bi_000 (-1.7021)`, `bt_000 (+1.4233)`, `bs_000 (+1.4217)`, `cn_002 (+1.4016)`, `ci_000 (+1.3847)`, `ag_003 (+1.2377)`, `cb_000 (-1.1195)`, `cm_000 (-1.0949)`, `aa_000 (+0.9611)`, `cl_000 (+0.8834)`.
- Global permutation importance (`n=8,000`, `97` sensors used by GBT): `#1 ck_000 (0.00145)`, `#2 cn_000 (0.00120)`, `#3 ay_006 (0.00096)`, `#4 ci_000 (0.00085)`, `#5 cc_000 (0.00075)`. Individual drops are small because Scania counters are strongly collinear across sensor families.

---

## Architecture & Engineering Features

- **Medallion SQLite Warehouse (`bronze → silver → gold`)** with **`8/8` automated SQL assertions**: exact cycle counts (`76,000`), train/test split (`60,000/16,000`), `170` sensors audited, `cd_000` quarantined, `8` `>50%` missing flagged, `850,015` missing train cells, and MNAR ratio `>2×`.
- **Pure-NumPy ML & Calibration Stack:** signed-log robust scaler, damped Newton-Raphson **IRLS L2 logistic regression** (Armijo backtracking line search + step clipping to prevent collinear divergence), fast binned **GBT**, **Platt** (with positivity clamp & backtracking) & **PAVA** isotonic calibration, and **Mondrian Split Conformal**.
- **SHA-256 Append-Only Audit Ledger (`results/audit_ledger.sqlite`):** `66` cryptographically chained governance events (`valid=True`, `head_hash: 94c00361c41265b7f994d0f1b48f27968f2d1c3a568ba5997ff0a5e79fb7173a`).
- **15-Endpoint FastAPI Service + Docker (`Dockerfile`, `docker-compose.yml`):** `/health`, `/dataset/summary`, `/dataset/assertions`, `/sensors/audit`, `/models/benchmark`, `/models/cv`, `/models/mnar-audit`, `/models/shift-q4`, `/conformal/summary`, `/economics/policies`, `/equity/fleet`, `/explain/global`, `/explain/case`, `/ledger/verify`, and `POST /predict/aps-failure`.
- **8-Command CLI (`fleet-ai`):** `run`, `verify-saved`, `summary`, `mnar`, `shift`, `equity`, `economics`, `score <json_path>`.
- **Automated Testing & CI:** `20/20` pytest tests across `6` test modules (`Python 3.11` & `3.12` on GitHub Actions) verifying warehouse assertions, model math, shift behavior, economics, equity, ledger integrity, API endpoints, and 7-tab Studio artifacts.

---

## Quickstart

```bash
# Install editable package with dev dependencies
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .

# Full pipeline (auto-downloads & SHA-256-verifies UCI #421 ~56.6 MB, ~54s)
fleet-ai run

# Verify committed artifacts, 8 SQL assertions, 3 charts, Studio & SHA-256 ledger
fleet-ai verify-saved

# Score a real failure sample
fleet-ai score examples/sample_aps_failure_truck.json

# Run full test suite
python -m pytest -v

# Start FastAPI server (or use docker compose up --build)
uvicorn fleet_aps_ai.api.app:app --reload
```

---

## Repository Structure

```text
fleet-aps-failure-conformal-ops-platform/
├── .github/workflows/tests.yml       # Python 3.11 & 3.12 CI + fleet-ai verify-saved
├── assets/                           # Three 180-dpi 4-panel Matplotlib figures
├── data/README.md                    # Dataset provenance & SHA-256 (zip excluded from Git)
├── docs/                             # 16h guide, Medallion doc, rubric & 7-tab Studio (index.html)
├── examples/sample_aps_failure_truck.json
├── results/                          # metrics.json, CSV summaries, ISO 55000 dossier, serving_model.json, audit_ledger.sqlite
├── src/fleet_aps_ai/                 # Modular package: data, models, evaluation, governance, reporting, web, api, cli
├── tests/                            # 6 pytest modules (20 tests)
├── Dockerfile & docker-compose.yml
├── pyproject.toml & requirements.txt
└── LICENSE                           # MIT (Alejandro Montejo de Luna)
```

---

## Citation & License

- **Dataset:** Scania CV AB (2016). *APS Failure at Scania Trucks*, UCI Machine Learning Repository (`#421`, `DOI: 10.24432/C51S51`, CC BY 4.0).
- **Code & Documentation:** MIT License — © **Alejandro Montejo de Luna**.
