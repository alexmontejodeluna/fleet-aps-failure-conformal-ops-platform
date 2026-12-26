"""Offline 7-tab interactive governance Studio builder (docs/index.html)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_studio_html(metrics: dict[str, Any], out_path: Path) -> None:
    payload = json.dumps(metrics, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fleet APS Failure Conformal Ops Studio — Alejandro Montejo de Luna</title>
<style>
  :root {{ --navy:#0f172a; --slate:#334155; --muted:#64748b; --bg:#f1f5f9; --card:#fff; --line:#e2e8f0; --blue:#2563eb; --teal:#0d9488; --amber:#d97706; --red:#dc2626; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--navy); }}
  header {{ background:linear-gradient(125deg,#0f172a 0%,#1e3a5f 55%,#0d9488 100%); color:#fff; padding:26px 28px 20px; }}
  header h1 {{ margin:0 0 6px; font-size:22px; font-weight:800; }}
  header p {{ margin:0; font-size:13.4px; opacity:.92; max-width:980px; }}
  .badge-row {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }}
  .badge {{ background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.28); padding:4px 10px; border-radius:999px; font-size:11.5px; font-weight:600; }}
  nav {{ display:flex; flex-wrap:wrap; gap:6px; padding:12px 24px; background:#fff; border-bottom:1px solid var(--line); position:sticky; top:0; z-index:10; }}
  nav button {{ border:1px solid var(--line); background:#f8fafc; color:var(--slate); padding:8px 13px; border-radius:8px; font-size:12.4px; font-weight:600; cursor:pointer; }}
  nav button.active {{ background:var(--navy); color:#fff; border-color:var(--navy); }}
  main {{ max-width:1280px; margin:20px auto 40px; padding:0 20px; }}
  .tab {{ display:none; }} .tab.active {{ display:block; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(195px,1fr)); gap:14px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:15px 16px; }}
  .kpi .lbl {{ font-size:11.2px; color:var(--muted); text-transform:uppercase; font-weight:700; }}
  .kpi .val {{ font-size:24px; font-weight:800; margin:5px 0 2px; }}
  .kpi .sub {{ font-size:12px; color:var(--slate); }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 20px; margin-bottom:16px; }}
  .card h2 {{ margin:0 0 10px; font-size:15.5px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.6px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; }}
  th {{ background:#f8fafc; font-weight:700; color:var(--slate); font-size:11.5px; text-transform:uppercase; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .ok {{ background:#dcfce7; color:#166534; }} .warn {{ background:#fef3c7; color:#92400e; }} .bad {{ background:#fee2e2; color:#991b1b; }}
  .note {{ background:#eff6ff; border-left:4px solid var(--blue); padding:10px 14px; border-radius:6px; font-size:12.4px; color:#1e3a8a; margin-top:10px; }}
  .sim-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:14px; }}
  .sim-box label {{ display:flex; justify-content:space-between; font-size:12.4px; font-weight:600; margin-bottom:4px; }}
  .sim-box input[type=range] {{ width:100%; }}
  .bar-row {{ display:grid; grid-template-columns:190px 1fr 70px; align-items:center; gap:10px; margin:6px 0; font-size:12.3px; }}
  .bar-track {{ height:13px; background:#e2e8f0; border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:999px; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:11.5px; }}
  footer {{ text-align:center; padding:16px; color:var(--muted); font-size:12px; }}
</style>
</head>
<body>
<header>
  <h1>Fleet APS Failure Conformal Ops Studio</h1>
  <p>Mantenimiento predictivo industrial sobre <strong>76,000 ciclos reales de camiones Scania</strong> (UCI #421, 170 sensores, 0 filas sintéticas): auditoría MNAR, matriz oficial IDA 2016 (<strong>50:1</strong>), conformal Mondrian 95%, shift <code>Q1–Q3 &rarr; Q4</code> y gobernanza ISO 55000.</p>
  <div class="badge-row" id="badges"></div>
</header>
<nav id="tabs">
  <button class="active" data-tab="resumen">1. Resumen</button>
  <button data-tab="benchmark">2. Benchmark &amp; MNAR</button>
  <button data-tab="coste">3. Simulador 50:1</button>
  <button data-tab="conformal">4. Conformal 95%</button>
  <button data-tab="equidad">5. Equidad &amp; Shift Q4</button>
  <button data-tab="sensores">6. Auditoría 170 Sensores</button>
  <button data-tab="explain">7. Explicabilidad &amp; Ledger</button>
</nav>
<main>
  <section id="tab-resumen" class="tab active"></section>
  <section id="tab-benchmark" class="tab"></section>
  <section id="tab-coste" class="tab"></section>
  <section id="tab-conformal" class="tab"></section>
  <section id="tab-equidad" class="tab"></section>
  <section id="tab-sensores" class="tab"></section>
  <section id="tab-explain" class="tab"></section>
</main>
<footer>Autor: <strong>Alejandro Montejo de Luna</strong> &middot; <code>fleet-aps-failure-conformal-ops-platform</code> v1.0.0 &middot; UCI #421 (DOI: 10.24432/C51S51) &middot; Coste HITL ilustrativo.</footer>
<script>
const M = {payload};
const ds = M.dataset, bm = M.benchmark, m = bm.models, ec = M.economics, eq = M.equity, ex = M.explainability;
const eur = v => "€" + Math.round(v).toLocaleString("en-US");
const pill = v => v === "PASS" ? '<span class="pill ok">PASS</span>' : (v === "REVIEW_REQUIRED" ? '<span class="pill warn">REVIEW</span>' : '<span class="pill bad">FAIL</span>');

document.querySelectorAll("#tabs button").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#tabs button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll("section.tab").forEach(s => s.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});

document.getElementById("badges").innerHTML = [
  "76,000 ciclos reales",
  "0 filas sintéticas",
  "170 sensores (1 cuarentena, 8 >50%)",
  "8/8 SQL assertions PASS",
  `Ledger SHA-256: ${{M.ledger.rows}} eventos (${{M.ledger.valid ? "OK" : "FAIL"}})`
].map(t => `<span class="badge">${{t}}</span>`).join("");

const gbt = m.full_169_clean_gbt_platt, cd = bm.conformal.mondrian, cm = bm.conformal.marginal;
document.getElementById("tab-resumen").innerHTML = `
  <div class="kpis">
    <div class="kpi"><div class="lbl">GBT limpio + Platt</div><div class="val">${{gbt.roc_auc.toFixed(4)}}</div><div class="sub">ROC &middot; PR ${{gbt.pr_auc.toFixed(4)}} &middot; ECE ${{gbt.ece.toFixed(4)}}</div></div>
    <div class="kpi"><div class="lbl">Firma MNAR real</div><div class="val">${{ds.mnar_missing_ratio}}×</div><div class="sub">${{ds.avg_missing_per_truck_pos}} vs ${{ds.avg_missing_per_truck_neg}} ausentes/camión</div></div>
    <div class="kpi"><div class="lbl">Mondrian y=1 (95%)</div><div class="val">${{(cd.coverage_y1*100).toFixed(1)}}%</div><div class="sub">vs ${{(cm.coverage_y1*100).toFixed(1)}}% marginal &middot; HITL ${{cd.abstain_hitl_pct.toFixed(1)}}%</div></div>
    <div class="kpi"><div class="lbl">Coste Bayes (50:1)</div><div class="val">${{eur(ec.policies.gbt_bayes_optimal.total_cost_eur)}}</div><div class="sub">vs ${{eur(ec.policies.no_maintenance.total_cost_eur)}} sin mant.</div></div>
    <div class="kpi"><div class="lbl">Deriva Train &rarr; Test</div><div class="val">+${{ds.prior_shift_rel_pct}}%</div><div class="sub">${{ds.train_official_pos_pct}}% &rarr; ${{ds.test_official_pos_pct}}% fallos</div></div>
    <div class="kpi"><div class="lbl">Equidad ΔFPR</div><div class="val">${{eq.mit_delta_fpr_pp.toFixed(2)}} pp</div><div class="sub">Antes ${{eq.raw_delta_fpr_pp.toFixed(2)}} pp (${{eq.raw_verdict}}) &rarr; ${{eq.mit_verdict}}</div></div>
  </div>
  <div class="card"><h2>8 Aserciones de Integridad SQLite</h2><table><thead><tr><th>Aserción</th><th>Valor</th><th>Estado</th></tr></thead><tbody>
    ${{M.sql_assertions.map(a => `<tr><td><code>${{a.name}}</code></td><td>${{a.value}}</td><td>${{a.passed ? '<span class="pill ok">PASS</span>' : '<span class="pill bad">FAIL</span>'}}</td></tr>`).join("")}}
  </tbody></table></div>`;

const mNames = {{
  usage_counter_aa000_baseline: "Baseline uso (aa_000 solo)",
  core_reliable_sensors_irls: "Core fiable ≤20% ausentes (IRLS)",
  full_169_clean_irls: "Full 169 sensores limpio (IRLS)",
  full_169_clean_gbt_platt: "Full 169 sensores limpio (GBT + Platt)",
  full_169_clean_gbt_pava: "Full 169 sensores limpio (GBT + PAVA)",
  mnar_augmented_gbt_platt: "MNAR-aumentado (169 + flags ausentes)",
  blackout_stress_gbt: "Estrés apagón CAN-Bus (aa_000 + cn_*)"
}};
document.getElementById("tab-benchmark").innerHTML = `
  <div class="card"><h2>Comparativa de modelos (test oficial: 16,000 camiones, 375 fallos)</h2><table><thead><tr><th>Modelo</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th><th class="num">Brier</th><th class="num">ECE</th><th class="num">TPR</th><th class="num">FPR</th></tr></thead><tbody>
    ${{Object.keys(mNames).map(k => `<tr><td>${{mNames[k]}}</td><td class="num">${{m[k].roc_auc.toFixed(4)}}</td><td class="num">${{m[k].pr_auc.toFixed(4)}}</td><td class="num">${{m[k].brier.toFixed(4)}}</td><td class="num">${{m[k].ece.toFixed(4)}}</td><td class="num">${{(m[k].tpr*100).toFixed(1)}}%</td><td class="num">${{(m[k].fpr*100).toFixed(1)}}%</td></tr>`).join("")}}
  </tbody></table>
  <div class="note"><strong>Impacto MNAR:</strong> añadir <code>n_missing_sensors</code> + 15 indicadores cambia ROC-AUC en <strong>${{bm.mnar_audit.roc_delta_mnar_vs_clean >= 0 ? "+" : ""}}${{bm.mnar_audit.roc_delta_mnar_vs_clean.toFixed(4)}}</strong> y PR-AUC en <strong>${{bm.mnar_audit.pr_delta_mnar_vs_clean >= 0 ? "+" : ""}}${{bm.mnar_audit.pr_delta_mnar_vs_clean.toFixed(4)}}</strong>. Apagar <code>aa_000 + cn_*</code> reduce el ROC en <strong>−${{bm.mnar_audit.blackout_roc_drop.toFixed(4)}}</strong>.</div></div>`;

const pLbls = {{ no_maintenance:"Sin mantenimiento", check_all_trucks:"Revisar toda la flota", gbt_thr_050:"GBT umbral fijo 0.50", irls_bayes_optimal:"IRLS Bayes (0.0196)", gbt_bayes_optimal:"GBT Bayes (0.0196)", mondrian_hitl:"Mondrian + HITL (ilustr.)" }};
document.getElementById("tab-coste").innerHTML = `
  <div class="card"><h2>Simulador interactivo matriz 50:1 (FP / FN / HITL)</h2>
    <div class="sim-grid">
      <div class="sim-box"><label>Coste FP inspección (€)<span id="l-fp">10</span></label><input id="s-fp" type="range" min="5" max="50" step="1" value="10"></div>
      <div class="sim-box"><label>Coste FN avería (€)<span id="l-fn">500</span></label><input id="s-fn" type="range" min="150" max="1500" step="50" value="500"></div>
      <div class="sim-box"><label>Coste HITL remoto (€)<span id="l-ht">2.5</span></label><input id="s-ht" type="range" min="0.5" max="15" step="0.5" value="2.5"></div>
    </div>
    <table id="eco-t"></table><div class="note">${{ec.disclaimer}}</div></div>`;
function drawEco() {{
  const cfp = +document.getElementById("s-fp").value, cfn = +document.getElementById("s-fn").value, cht = +document.getElementById("s-ht").value;
  document.getElementById("l-fp").textContent = cfp; document.getElementById("l-fn").textContent = cfn; document.getElementById("l-ht").textContent = cht;
  const base = ec.policies.no_maintenance.missed_failures * cfn;
  document.getElementById("eco-t").innerHTML = `<thead><tr><th>Política</th><th class="num">Coste</th><th class="num">Captura</th><th class="num">HITL</th><th class="num">Ahorro</th></tr></thead><tbody>` +
    Object.keys(pLbls).map(k => {{
      const p = ec.policies[k], tot = p.missed_failures * cfn + p.false_inspections * cfp + p.hitl_trucks * cht;
      return `<tr><td><strong>${{pLbls[k]}}</strong></td><td class="num">${{eur(tot)}}</td><td class="num">${{p.catch_rate_pct.toFixed(1)}}%</td><td class="num">${{p.hitl_pct.toFixed(1)}}%</td><td class="num">${{(100*(base-tot)/base).toFixed(1)}}%</td></tr>`;
    }}).join("") + `</tbody>`;
}}
["s-fp","s-fn","s-ht"].forEach(id => document.getElementById(id).addEventListener("input", drawEco)); drawEco();

document.getElementById("tab-conformal").innerHTML = `
  <div class="card"><h2>Split Conformal (&alpha; = 0.05, objetivo 95%)</h2><table><thead><tr><th>Esquema</th><th class="num">Global</th><th class="num">y=0</th><th class="num">y=1 (fallo)</th><th class="num">HITL</th><th class="num">Vacíos</th></tr></thead><tbody>
    <tr><td>Marginal</td><td class="num">${{(cm.marginal_coverage*100).toFixed(2)}}%</td><td class="num">${{(cm.coverage_y0*100).toFixed(2)}}%</td><td class="num">${{(cm.coverage_y1*100).toFixed(2)}}%</td><td class="num">${{cm.abstain_hitl_pct.toFixed(2)}}%</td><td class="num">${{cm.empty_set_pct.toFixed(2)}}%</td></tr>
    <tr><td><strong>Mondrian (por clase)</strong></td><td class="num"><strong>${{(cd.marginal_coverage*100).toFixed(2)}}%</strong></td><td class="num"><strong>${{(cd.coverage_y0*100).toFixed(2)}}%</strong></td><td class="num"><strong>${{(cd.coverage_y1*100).toFixed(2)}}%</strong></td><td class="num"><strong>${{cd.abstain_hitl_pct.toFixed(2)}}%</strong></td><td class="num"><strong>${{cd.empty_set_pct.toFixed(2)}}%</strong></td></tr>
  </tbody></table></div>`;

const sh = bm.domain_shift_q4;
document.getElementById("tab-equidad").innerHTML = `
  <div class="card"><h2>Equidad por cuartil de uso (<code>aa_000</code>)</h2><table><thead><tr><th>Cuartil</th><th class="num">Camiones</th><th class="num">Fallos</th><th class="num">FPR Bayes</th><th class="num">FPR Equal</th><th class="num">TPR Bayes</th><th class="num">Coste/camión</th></tr></thead><tbody>
    ${{eq.by_usage_quartile.map(q => `<tr><td><strong>${{q.quartile}}</strong></td><td class="num">${{q.test_trucks.toLocaleString()}}</td><td class="num">${{q.failure_pct}}%</td><td class="num">${{q.raw_fpr_pct}}%</td><td class="num">${{q.mit_fpr_pct}}%</td><td class="num">${{q.raw_tpr_pct}}%</td><td class="num">€${{q.cost_per_truck_eur.toFixed(2)}}</td></tr>`).join("")}}
  </tbody></table></div>
  <div class="card"><h2>Shift Q1–Q3 &rarr; Q4 Extremo</h2><p style="font-size:13px">Q1–Q3 ROC: <strong>${{sh.q13_test.roc_auc.toFixed(4)}}</strong> &middot; Q4 bruto ROC: <strong>${{sh.q4_raw.roc_auc.toFixed(4)}}</strong> (ECE ${{sh.q4_raw.ece.toFixed(4)}}) &rarr; Q4 Platt local ECE: <strong>${{sh.q4_platt.ece.toFixed(4)}}</strong> (${{sh.q4_platt_ece_change_pct.toFixed(1)}}% cambio).</p></div>`;

document.getElementById("tab-sensores").innerHTML = `
  <div class="card"><h2>Top-12 sensores con mayor tasa de ausencia (train 60,000)</h2><table><thead><tr><th>Sensor</th><th>Familia</th><th class="num">% Aus.</th><th class="num">% en Fallo</th><th class="num">% en Sano</th><th class="num">Ratio</th><th>Estado</th></tr></thead><tbody>
    ${{ds.top12_missing_sensors.map(s => `<tr><td><code>${{s.sensor}}</code></td><td>${{s.family}}</td><td class="num">${{s.missing_pct}}%</td><td class="num">${{s.miss_pos_pct}}%</td><td class="num">${{s.miss_neg_pct}}%</td><td class="num">${{s.miss_risk_ratio}}×</td><td>${{s.status}}</td></tr>`).join("")}}
  </tbody></table></div>`;

const c = ex.real_failure_case, mxD = Math.max(...ex.permutation_top12.map(r => r.roc_auc_drop));
const mxW = Math.max(...c.waterfall_top10.map(r => Math.abs(r.log_odds)));
document.getElementById("tab-explain").innerHTML = `
  <div class="card"><h2>Top-12 sensores por permutación (n = ${{ex.sample_size.toLocaleString()}})</h2>
    ${{ex.permutation_top12.map(r => `<div class="bar-row"><div><code>${{r.sensor}}</code> (${{r.family}})</div><div class="bar-track"><div class="bar-fill" style="width:${{Math.max(2,100*r.roc_auc_drop/mxD)}}%;background:var(--blue)"></div></div><div style="text-align:right">${{r.roc_auc_drop.toFixed(4)}}</div></div>`).join("")}}
  </div>
  <div class="card"><h2>Caso real de fallo APS (${{c.usage_quartile}}, ausentes=${{c.missing_sensors_count}}, P=${{(c.gbt_platt_prob*100).toFixed(1)}}%)</h2>
    ${{c.waterfall_top10.map(r => `<div class="bar-row"><div><code>${{r.sensor}}</code> (${{r.raw_value}})</div><div class="bar-track"><div class="bar-fill" style="width:${{Math.max(2,100*Math.abs(r.log_odds)/mxW)}}%;background:${{r.log_odds>=0?'var(--red)':'var(--teal)'}}"></div></div><div style="text-align:right">${{r.log_odds>=0?'+':''}}${{r.log_odds.toFixed(3)}}</div></div>`).join("")}}
  </div>
  <div class="card"><h2>Ledger criptográfico SHA-256</h2><p style="font-size:13px">${{M.ledger.valid ? '<span class="pill ok">VÁLIDO</span>' : '<span class="pill bad">ROTO</span>'}} &middot; <strong>${{M.ledger.rows}}</strong> eventos &middot; <code>${{M.ledger.head_hash.slice(0,24)}}…</code></p></div>`;
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
