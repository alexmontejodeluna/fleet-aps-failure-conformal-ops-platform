"""Generate three 180-dpi 4-panel Matplotlib figures for UCI #421 Scania APS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
PURPLE = "#7C3AED"
BG = "#F8FAFC"
GRID = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": BG,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
    }
)


def _footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=7.8, color=MUTED)


def _chart1_cost_and_mnar(metrics: dict[str, Any], out_path: Path) -> None:
    ds = metrics["dataset"]
    m = metrics["benchmark"]["models"]
    ec = metrics["economics"]["policies"]
    sw = metrics["economics"]["threshold_sweep"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.suptitle(
        "Fallos APS Scania: Coste Asimétrico 50:1, MNAR y Estrés CAN-Bus",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )
    fig.text(
        0.5,
        0.935,
        "UCI #421 (76,000 ciclos reales, 170 sensores · 0 filas sintéticas) · Matriz oficial IDA 2016: €10 FP / €500 FN",
        ha="center",
        fontsize=9.3,
        color=SLATE,
    )

    # Panel A: 6-model ROC & PR
    ax = axes[0, 0]
    order = [
        ("usage_counter_aa000_baseline", "aa_000\nsolo"),
        ("core_reliable_sensors_irls", "Core ≤20%\nIRLS"),
        ("full_169_clean_irls", "Full 169\nIRLS"),
        ("full_169_clean_gbt_platt", "Full 169\nGBT+Platt"),
        ("mnar_augmented_gbt_platt", "MNAR+169\nGBT+Platt"),
        ("blackout_stress_gbt", "Apagón\nCAN-Bus"),
    ]
    x = np.arange(len(order))
    w = 0.36
    rocs = [m[k]["roc_auc"] for k, _ in order]
    prs = [m[k]["pr_auc"] for k, _ in order]
    b1 = ax.bar(x - w / 2, rocs, w, color=[SLATE, BLUE, BLUE, TEAL, PURPLE, CRIMSON], label="ROC-AUC")
    b2 = ax.bar(x + w / 2, prs, w, color="#94A3B8", alpha=0.88, label="PR-AUC")
    for b, v in zip(b1, rocs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=6.9, fontweight="bold", color=NAVY)
    for b, v in zip(b2, prs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=6.7, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in order], fontsize=7.8)
    ax.set_ylim(0, 1.25)
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("Puntuación (test oficial 16,000)")
    ax.set_title("A. Comparativa de 6 modelos y estrés CAN-Bus")
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    # Panel B: Top-10 missing sensors (highlighting >50% threshold)
    ax = axes[0, 1]
    top10 = ds["top12_missing_sensors"][:10]
    yn = np.arange(len(top10))
    mp = [s["missing_pct"] for s in top10]
    cols = [CRIMSON if v > 50 else AMBER for v in mp]
    bars = ax.barh(yn, mp, color=cols, height=0.62)
    ax.axvline(50.0, color=NAVY, linestyle="--", linewidth=1.2, label="Umbral 50%")
    for b, v, s in zip(bars, mp, top10):
        ax.text(
            v + 1.5,
            b.get_y() + b.get_height() / 2,
            f"{v:.1f}% ({s['miss_risk_ratio']:.1f}×)",
            va="center",
            fontsize=7.2,
            color=NAVY,
            bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.88, "pad": 1.0},
        )
    ax.set_yticks(yn)
    ax.set_yticklabels([s["sensor"] for s in top10], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("% ausentes en train (ratio fallo/sano)")
    ax.set_title(f"B. Top-10 sensores ausentes (MNAR: {ds['avg_missing_per_truck_pos']} vs {ds['avg_missing_per_truck_neg']})")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel C: Official 50:1 policy cost (EUR thousands)
    ax = axes[1, 0]
    p_ord = [
        ("no_maintenance", "Sin mantenimiento"),
        ("check_all_trucks", "Revisar toda flota"),
        ("gbt_thr_050", "GBT thr 0.50"),
        ("irls_bayes_optimal", "IRLS Bayes 0.0196"),
        ("gbt_bayes_optimal", "GBT Bayes 0.0196"),
        ("mondrian_hitl", "Mondrian + HITL*"),
    ]
    yp = np.arange(len(p_ord))
    vals = [ec[k]["total_cost_eur"] / 1000.0 for k, _ in p_ord]
    max_v = max(vals)
    bars = ax.barh(yp, vals, color=[CRIMSON, SLATE, AMBER, BLUE, PURPLE, TEAL], height=0.62)
    for b, (k, _) in zip(bars, p_ord):
        v = b.get_width()
        cr = ec[k]["catch_rate_pct"]
        ax.text(v + max_v * 0.02, b.get_y() + b.get_height() / 2, f"€{v:.1f}k ({cr:.1f}%)", va="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.set_yticks(yp)
    ax.set_yticklabels([l for _, l in p_ord], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, max_v * 1.40)
    ax.set_xlabel("Coste total (€ miles · *HITL ilustrativo)")
    ax.set_title("C. Coste oficial IDA 2016 (50:1) y % captura")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel D: Cost vs threshold curve
    ax = axes[1, 1]
    thrs = [r["threshold"] for r in sw]
    cs = [r["total_cost_eur"] / 1000.0 for r in sw]
    cat = [r["catch_rate_pct"] for r in sw]
    ax.plot(thrs, cs, marker="o", linewidth=2.1, markersize=4.5, color=BLUE, label="Coste (€k)")
    ax.axvline(metrics["economics"]["assumptions"]["bayes_threshold"], color=TEAL, linestyle="--", linewidth=1.4, label="Bayes 0.0196")
    ax.set_xlabel("Umbral de probabilidad de fallo APS")
    ax.set_ylabel("Coste total (€ miles)", color=BLUE)
    ax.tick_params(axis="y", labelcolor=BLUE)
    ax.set_ylim(0, max(cs) * 1.28)
    ax.grid(True, alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(thrs, cat, marker="s", linewidth=1.7, linestyle="-.", markersize=4.0, color=CRIMSON, label="Captura (%)")
    ax2.set_ylabel("Captura de fallos (%)", color=CRIMSON)
    ax2.tick_params(axis="y", labelcolor=CRIMSON)
    ax2.set_ylim(0, 118)
    ax.set_title("D. Trampa del umbral 0.50 frente al óptimo Bayes")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, fontsize=7.5, frameon=True, facecolor="#FFFFFF")

    _footer(fig, "Autor: Alejandro Montejo de Luna · fleet-aps-failure-conformal-ops-platform v1.0.0 · UCI #421 (DOI: 10.24432/C51S51)")
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _chart2_conformal_and_shift(metrics: dict[str, Any], out_path: Path) -> None:
    bm = metrics["benchmark"]
    cal = bm["calibration_curves"]
    cm, cd = bm["conformal"]["marginal"], bm["conformal"]["mondrian"]
    sh = bm["domain_shift_q4"]
    cv = bm["cv_5fold"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.suptitle(
        "Calibración, Garantías Conformales 95%, Shift Q4 y Validación 5-Fold",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )
    fig.text(
        0.5,
        0.935,
        "Objetivo cobertura 95% (α=0.05) · Shift real Q1–Q3 → Q4 Uso Extremo · 60,000 ciclos CV estratificada",
        ha="center",
        fontsize=9.3,
        color=SLATE,
    )

    # Panel A: Reliability curve
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.2, label="Perfecta")
    for key, lbl, clr, mk in (("raw", "GBT bruto", AMBER, "^"), ("platt", "GBT + Platt", TEAL, "o"), ("pava", "GBT + PAVA", BLUE, "s")):
        pts = cal[key]
        ax.plot([p["mean_pred"] for p in pts], [p["empirical_rate"] for p in pts], marker=mk, linewidth=2.0, markersize=4.8, color=clr, label=f"{lbl} (ECE {bm['models'][f'full_169_clean_gbt_{key}']['ece']:.4f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.15)
    ax.grid(True, alpha=0.8)
    ax.set_xlabel("Probabilidad predicha media (bins uniformes)")
    ax.set_ylabel("Frecuencia empírica de fallo APS")
    ax.set_title("A. Diagrama de fiabilidad (bins uniformes)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # Panel B: Marginal vs Mondrian (alpha=0.05)
    ax = axes[0, 1]
    groups = ["Global", "Clase y=0\n(sano)", "Clase y=1\n(fallo APS)", "Abstención\nHITL (%)"]
    mv = [cm["marginal_coverage"] * 100, cm["coverage_y0"] * 100, cm["coverage_y1"] * 100, cm["abstain_hitl_pct"]]
    dv = [cd["marginal_coverage"] * 100, cd["coverage_y0"] * 100, cd["coverage_y1"] * 100, cd["abstain_hitl_pct"]]
    xg = np.arange(4)
    w = 0.36
    b1 = ax.bar(xg - w / 2, mv, w, color=SLATE, label="Marginal")
    b2 = ax.bar(xg + w / 2, dv, w, color=TEAL, label="Mondrian")
    ax.axhline(95.0, color=CRIMSON, linestyle="--", linewidth=1.2, label="Objetivo 95%")
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            if 87.0 <= v <= 99.0:
                ax.text(b.get_x() + b.get_width() / 2, v - 3.5, f"{v:.1f}%", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#FFFFFF")
            else:
                ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=NAVY)
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=8.4)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("B. Cobertura Conformal: Marginal vs Mondrian (α=0.05)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.7, frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel C: Q1-Q3 -> Q4 Extreme Shift
    ax = axes[1, 0]
    cats = ["Q1–Q3\n(in-domain)", "Q4 Extremo\n(bruto)", "Q4 Extremo\n(+Platt local)"]
    vr = [sh["q13_test"]["roc_auc"], sh["q4_raw"]["roc_auc"], sh["q4_platt"]["roc_auc"]]
    ve = [sh["q13_test"]["ece"], sh["q4_raw"]["ece"], sh["q4_platt"]["ece"]]
    xc = np.arange(3)
    br = ax.bar(xc - 0.18, vr, 0.34, color=[BLUE, AMBER, TEAL], label="ROC-AUC (izq.)")
    for b, v in zip(br, vr):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.set_ylim(0.75, 1.12)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylabel("ROC-AUC")
    ax.grid(axis="y", alpha=0.8)
    ax2 = ax.twinx()
    be = ax2.bar(xc + 0.18, ve, 0.34, color=CRIMSON, alpha=0.72, label="ECE (der.)")
    for b, v in zip(be, ve):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.4f}", ha="center", fontsize=7.3, fontweight="bold", color=CRIMSON)
    ax2.set_ylim(0, max(ve) * 2.0 + 0.005)
    ax2.set_ylabel("ECE (menor = mejor)", color=CRIMSON)
    ax2.tick_params(axis="y", labelcolor=CRIMSON)
    ax.set_title("C. Shift de carga: Q1–Q3 → Q4 Uso Extremo")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.7, frameon=True, facecolor="#FFFFFF")

    # Panel D: 5-fold CV stability
    ax = axes[1, 1]
    folds = [f"F{r['fold']}" for r in cv["folds"]]
    xf = np.arange(len(folds))
    ax.plot(xf, [r["gbt_roc"] for r in cv["folds"]], marker="o", linewidth=2.2, color=TEAL, label=f"GBT ROC ({cv['gbt_roc_mean']:.4f} ± {cv['gbt_roc_std']:.4f})")
    ax.plot(xf, [r["irls_roc"] for r in cv["folds"]], marker="s", linewidth=2.0, color=BLUE, label=f"IRLS ROC ({cv['irls_roc_mean']:.4f} ± {cv['irls_roc_std']:.4f})")
    ax.plot(xf, [r["gbt_pr"] for r in cv["folds"]], marker="^", linewidth=1.8, linestyle="--", color=PURPLE, label=f"GBT PR ({cv['gbt_pr_mean']:.4f})")
    ax.set_xticks(xf)
    ax.set_xticklabels(folds)
    ax.set_ylim(0.55, 1.09)
    ax.set_ylabel("Puntuación")
    ax.set_title("D. Estabilidad CV estratificada 5-fold (n=60,000)")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")
    ax.grid(True, alpha=0.8)

    _footer(fig, "Autor: Alejandro Montejo de Luna · fleet-aps-failure-conformal-ops-platform v1.0.0 · Datos 100% reales UCI #421")
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _chart3_equity_and_explain(metrics: dict[str, Any], out_path: Path) -> None:
    eq = metrics["equity"]
    ex = metrics["explainability"]
    qs = eq["by_usage_quartile"]
    rg = eq["by_telemetry_regime"]
    case = ex["real_failure_case"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.suptitle(
        "Equidad por Cuartil de Uso, Régimen de Telemetría y Explicabilidad",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )
    fig.text(
        0.5,
        0.935,
        f"Cuartiles ΔFPR {eq['raw_delta_fpr_pp']:.2f} pp ({eq['raw_verdict']}) → Equal-FPR {eq['mit_delta_fpr_pp']:.2f} pp ({eq['mit_verdict']})",
        ha="center",
        fontsize=9.3,
        color=SLATE,
    )

    # Panel A: Quartiles FPR raw vs Equal-FPR
    ax = axes[0, 0]
    qlbl = [q["quartile"] for q in qs]
    xq = np.arange(len(qs))
    w = 0.35
    b1 = ax.bar(xq - w / 2, [q["raw_fpr_pct"] for q in qs], w, color=CRIMSON, alpha=0.85, label="FPR Bayes global")
    b2 = ax.bar(xq + w / 2, [q["mit_fpr_pct"] for q in qs], w, color=TEAL, label="FPR Equal-FPR")
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.set_xticks(xq)
    ax.set_xticklabels(qlbl, fontsize=8.4)
    ax.set_ylim(0, max(max(q["raw_fpr_pct"] for q in qs), max(q["mit_fpr_pct"] for q in qs)) * 1.38 + 2)
    ax.set_ylabel("FPR (%)")
    ax.set_title("A. Falsos positivos por cuartil de uso (aa_000)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel B: Telemetry completeness regime
    ax = axes[0, 1]
    rlbl = [f"{r['regime']}\n({r['test_trucks']:,})" for r in rg]
    xr = np.arange(len(rg))
    b1 = ax.bar(xr - w / 2, [r["tpr_pct"] for r in rg], w, color=TEAL, label="TPR / Captura (%)")
    b2 = ax.bar(xr + w / 2, [r["fpr_pct"] for r in rg], w, color=AMBER, label="FPR (%)")
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
    ax.set_xticks(xr)
    ax.set_xticklabels(rlbl, fontsize=8.4)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("B. Rendimiento según integridad de telemetría")
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel C: Top-12 permutation importance
    ax = axes[1, 0]
    p12 = ex["permutation_top12"]
    yp = np.arange(len(p12))
    drops = [r["roc_auc_drop"] for r in p12]
    max_d = max(drops) if drops else 0.01
    bars = ax.barh(yp, drops, color=BLUE, height=0.64)
    for b, v in zip(bars, drops):
        ax.text(v + max_d * 0.025, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.2, color=NAVY)
    ax.set_yticks(yp)
    ax.set_yticklabels([f"{r['sensor']} ({r['family']})" for r in p12], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, max_d * 1.28)
    ax.set_xlabel("Caída de ROC-AUC al permutar sensor")
    ax.set_title(f"C. Top-12 sensores (permutación n={ex['sample_size']:,})")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel D: Exact IRLS log-odds waterfall on 1 real failure
    ax = axes[1, 1]
    wf = case["waterfall_top10"]
    yw = np.arange(len(wf))
    wv = [r["log_odds"] for r in wf]
    span = max(abs(v) for v in wv) if wv else 1.0
    bars = ax.barh(yw, wv, color=[CRIMSON if v >= 0 else TEAL for v in wv], height=0.62)
    ax.axvline(0, color=SLATE, linewidth=0.9)
    for b, v in zip(bars, wv):
        ax.text(v + (span * 0.03 if v >= 0 else -span * 0.03), b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", ha=("left" if v >= 0 else "right"), fontsize=7.2, color=NAVY)
    ax.set_yticks(yw)
    ax.set_yticklabels([f"{r['sensor']} ({r['raw_value']:.0f})" for r in wf], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(-span * 1.38, span * 1.38)
    ax.set_xlabel("Contribución log-odds (IRLS)")
    ax.set_title(f"D. Caso real fallo APS ({case['usage_quartile']}, miss={case['missing_sensors_count']}, P={case['gbt_platt_prob']*100:.1f}%)")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)

    _footer(fig, "Autor: Alejandro Montejo de Luna · fleet-aps-failure-conformal-ops-platform v1.0.0 · Atribución exacta log-odds sobre caso real UCI #421")
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_all_charts(metrics: dict[str, Any], assets_dir: Path) -> list[str]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "fleet_aps_cost_and_mnar.png",
        "fleet_conformal_and_shift.png",
        "fleet_equity_and_explain.png",
    ]
    _chart1_cost_and_mnar(metrics, assets_dir / names[0])
    _chart2_conformal_and_shift(metrics, assets_dir / names[1])
    _chart3_equity_and_explain(metrics, assets_dir / names[2])
    return names
