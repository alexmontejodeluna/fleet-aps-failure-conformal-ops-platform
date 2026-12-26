# Guía Docente (16 h) — Mantenimiento Predictivo, Coste 50:1 y Gobernanza ISO 55000

| Bloque | Horas | Práctica | Evidencia |
|---|---:|---|---|
| **1. Auditoría de 170 sensores & MNAR** | 4 h | Verificar SHA-256 de UCI #421, inspeccionar `cd_000` y los `8` sensores `>50%` ausentes (`2.10×` MNAR en fallos). | Informe de calidad de telemetría. |
| **2. Coste asimétrico 50:1** | 4 h | Comparar umbral `0.50` frente a Bayes óptimo `10/510 = 0.0196` y `Remote Diagnostics HITL` en el Studio. | Análisis de ahorro frente a `no_maintenance`. |
| **3. Conformal 95% & Shift Q4** | 4 h | Comparar Marginal vs Mondrian (`α=0.05`) y el salto `Q1–Q3 → Q4 Extremo`. | Recomendación de recalibración local. |
| **4. Equidad, apagón CAN & auditoría** | 4 h | Analizar `ΔFPR` por cuartil, impacto del apagón `aa_000 + cn_*` y verificar el ledger SHA-256. | Dictamen ejecutivo ISO 55000. |
