"""Generate ISO 55000 Asset Management & Industrial AI governance dossier."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_dossier(metrics: dict[str, Any], out_path: Path) -> None:
    ds = metrics["dataset"]
    bm = metrics["benchmark"]
    m = bm["models"]
    ec = metrics["economics"]["policies"]
    eq = metrics["equity"]
    led = metrics["ledger"]
    cm, cd = bm["conformal"]["marginal"], bm["conformal"]["mondrian"]

    lines = [
        "# Dossier de Gobernanza IA Industrial — ISO 55000 y Seguridad de Flotas",
        "",
        "- **Plataforma:** `fleet-aps-failure-conformal-ops-platform` v1.0.0",
        "- **Autor:** Alejandro Montejo de Luna",
        f"- **Dataset real:** UCI #421 APS Failure at Scania Trucks (`DOI: 10.24432/C51S51`, **{ds['bronze_total_cycles']:,}** ciclos reales, **0 filas sintéticas**)",
        f"- **SHA-256 verificado:** `{ds['zip_sha256']}`",
        f"- **Ledger criptográfico:** `{led['rows']}` eventos SHA-256 (`valid={led['valid']}`)",
        "",
        "## 1. Resumen de calidad de telemetría (170 sensores)",
        "",
        f"- `1` sensor constante en cuarentena: `{', '.join(ds['quarantined_constant_sensors'])}`.",
        f"- `8` sensores con `>50%` ausentes: `{', '.join(ds['high_missing_gt50_sensors'])}`.",
        f"- **Señal MNAR real:** camiones con fallo promedian **`{ds['avg_missing_per_truck_pos']}`** sensores ausentes frente a **`{ds['avg_missing_per_truck_neg']}`** en sanos (**`{ds['mnar_missing_ratio']}×`**).",
        f"- **Deriva real de prevalencia (`train → test`):** `{ds['train_official_pos_pct']:.3f}% → {ds['test_official_pos_pct']:.3f}%` (`+{ds['prior_shift_rel_pct']:.1f}%`).",
        "",
        "## 2. Benchmark oficial (16,000 camiones test, 375 fallos reales)",
        "",
        "| Modelo | ROC-AUC | PR-AUC | Brier | ECE |",
        "|---|---:|---:|---:|---:|",
        f"| `aa_000` (contador uso) | {m['usage_counter_aa000_baseline']['roc_auc']:.4f} | {m['usage_counter_aa000_baseline']['pr_auc']:.4f} | {m['usage_counter_aa000_baseline']['brier']:.4f} | {m['usage_counter_aa000_baseline']['ece']:.4f} |",
        f"| Core `≤20%` miss (IRLS) | {m['core_reliable_sensors_irls']['roc_auc']:.4f} | {m['core_reliable_sensors_irls']['pr_auc']:.4f} | {m['core_reliable_sensors_irls']['brier']:.4f} | {m['core_reliable_sensors_irls']['ece']:.4f} |",
        f"| Full 169 limpio (IRLS) | {m['full_169_clean_irls']['roc_auc']:.4f} | {m['full_169_clean_irls']['pr_auc']:.4f} | {m['full_169_clean_irls']['brier']:.4f} | {m['full_169_clean_irls']['ece']:.4f} |",
        f"| **Full 169 limpio (GBT + Platt)** | **{m['full_169_clean_gbt_platt']['roc_auc']:.4f}** | **{m['full_169_clean_gbt_platt']['pr_auc']:.4f}** | **{m['full_169_clean_gbt_platt']['brier']:.4f}** | **{m['full_169_clean_gbt_platt']['ece']:.4f}** |",
        f"| MNAR-aumentado (GBT + Platt) | {m['mnar_augmented_gbt_platt']['roc_auc']:.4f} | {m['mnar_augmented_gbt_platt']['pr_auc']:.4f} | {m['mnar_augmented_gbt_platt']['brier']:.4f} | {m['mnar_augmented_gbt_platt']['ece']:.4f} |",
        f"| Estrés apagón CAN (`aa_000 + cn_*`) | {m['blackout_stress_gbt']['roc_auc']:.4f} | {m['blackout_stress_gbt']['pr_auc']:.4f} | {m['blackout_stress_gbt']['brier']:.4f} | {m['blackout_stress_gbt']['ece']:.4f} |",
        "",
        "## 3. Garantías conformales (α = 0.05, objetivo 95%)",
        "",
        f"- **Marginal:** `y=0` `{cm['coverage_y0']*100:.2f}%`, `y=1` `{cm['coverage_y1']*100:.2f}%`, vacíos `{cm['empty_set_pct']:.2f}%`.",
        f"- **Mondrian:** `y=0` `{cd['coverage_y0']*100:.2f}%`, `y=1` `{cd['coverage_y1']*100:.2f}%`, HITL `{cd['abstain_hitl_pct']:.2f}%`, vacíos `{cd['empty_set_pct']:.2f}%`.",
        "",
        "## 4. Coste oficial IDA 2016 (`FP=€10`, `FN=€500`, 50:1)",
        "",
        f"> *Aviso honesto:* {metrics['economics']['disclaimer']}",
        "",
        "| Política | Coste total (€) | Captura (%) | HITL (%) |",
        "|---|---:|---:|---:|",
    ]
    for k, lbl in (("no_maintenance", "Sin mantenimiento"), ("check_all_trucks", "Revisar toda la flota"), ("gbt_thr_050", "GBT umbral fijo `0.50`"), ("irls_bayes_optimal", "IRLS Bayes (`0.0196`)"), ("gbt_bayes_optimal", "GBT Bayes (`0.0196`)"), ("mondrian_hitl", "**Mondrian + HITL**")):
        p = ec[k]
        lines.append(f"| {lbl} | €{p['total_cost_eur']:,.2f} | {p['catch_rate_pct']:.2f}% | {p['hitl_pct']:.2f}% |")
    lines.extend(
        [
            "",
            "## 5. Equidad por cuartil de uso (`Q1..Q4`)",
            "",
            f"- Umbral Bayes: `ΔFPR = {eq['raw_delta_fpr_pp']:.2f} pp` (`{eq['raw_verdict']}`) → Equal-FPR: `ΔFPR = {eq['mit_delta_fpr_pp']:.2f} pp` (`{eq['mit_verdict']}`).",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
