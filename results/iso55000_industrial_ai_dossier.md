# Dossier de Gobernanza IA Industrial — ISO 55000 y Seguridad de Flotas

- **Plataforma:** `fleet-aps-failure-conformal-ops-platform` v1.0.0
- **Autor:** Alejandro Montejo de Luna
- **Dataset real:** UCI #421 APS Failure at Scania Trucks (`DOI: 10.24432/C51S51`, **76,000** ciclos reales, **0 filas sintéticas**)
- **SHA-256 verificado:** `5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89`
- **Ledger criptográfico:** `66` eventos SHA-256 (`valid=True`)

## 1. Resumen de calidad de telemetría (170 sensores)

- `1` sensor constante en cuarentena: `cd_000`.
- `8` sensores con `>50%` ausentes: `ab_000, bm_000, bn_000, bo_000, bp_000, bq_000, br_000, cr_000`.
- **Señal MNAR real:** camiones con fallo promedian **`29.15`** sensores ausentes frente a **`13.91`** en sanos (**`2.1×`**).
- **Deriva real de prevalencia (`train → test`):** `1.667% → 2.344%` (`+40.6%`).

## 2. Benchmark oficial (16,000 camiones test, 375 fallos reales)

| Modelo | ROC-AUC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| `aa_000` (contador uso) | 0.9751 | 0.5499 | 0.0146 | 0.0051 |
| Core `≤20%` miss (IRLS) | 0.9917 | 0.8661 | 0.0073 | 0.0022 |
| Full 169 limpio (IRLS) | 0.9925 | 0.8690 | 0.0071 | 0.0019 |
| **Full 169 limpio (GBT + Platt)** | **0.9935** | **0.8345** | **0.0086** | **0.0036** |
| MNAR-aumentado (GBT + Platt) | 0.9935 | 0.8337 | 0.0086 | 0.0035 |
| Estrés apagón CAN (`aa_000 + cn_*`) | 0.9913 | 0.7676 | 0.0129 | 0.0122 |

## 3. Garantías conformales (α = 0.05, objetivo 95%)

- **Marginal:** `y=0` `96.84%`, `y=1` `1.60%`, vacíos `5.27%`.
- **Mondrian:** `y=0` `95.39%`, `y=1` `96.00%`, HITL `0.00%`, vacíos `1.01%`.

## 4. Coste oficial IDA 2016 (`FP=€10`, `FN=€500`, 50:1)

> *Aviso honesto:* FP (€10) y FN (€500) siguen la matriz oficial IDA 2016 (50:1). El nivel Remote Diagnostics HITL (€2.50/camión, 75% captura / 15% confirmación FP) es ilustrativo.

| Política | Coste total (€) | Captura (%) | HITL (%) |
|---|---:|---:|---:|
| Sin mantenimiento | €187,500.00 | 0.00% | 0.00% |
| Revisar toda la flota | €156,250.00 | 100.00% | 0.00% |
| GBT umbral fijo `0.50` | €68,490.00 | 63.73% | 0.00% |
| IRLS Bayes (`0.0196`) | €15,080.00 | 94.93% | 0.00% |
| GBT Bayes (`0.0196`) | €13,260.00 | 95.73% | 0.00% |
| **Mondrian + HITL** | €13,150.00 | 96.00% | 0.00% |

## 5. Equidad por cuartil de uso (`Q1..Q4`)

- Umbral Bayes: `ΔFPR = 14.14 pp` (`FAIL`) → Equal-FPR: `ΔFPR = 0.13 pp` (`PASS`).
