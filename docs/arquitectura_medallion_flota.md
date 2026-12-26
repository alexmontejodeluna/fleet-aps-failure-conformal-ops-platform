# Arquitectura Medallion SQLite — Flota Pesada Scania (UCI #421)

1. **Ingesta SHA-256:** descarga/verifica `scania_aps_uci421.zip` (`56,618,034` bytes, `DOI: 10.24432/C51S51`, excluido de Git).
2. **Bronze (`bronze_dataset_summary`):** `60,000` ciclos train (`1,000` fallos `1.667%`) + `16,000` ciclos test (`375` fallos `2.344%`), **deriva real de prevalencia `+40.6%`**.
3. **Silver (`silver_sensor_audit`):** audita los **`170` sensores** estrictamente sobre train (`cd_000` en cuarentena constante, `8` sensores `>50%` ausentes marcados, `850,015` celdas ausentes = `8.33%`).
4. **Gold (`gold_fleet_cycles`):** `76,000` filas con imputación por medianas de `train`, cuartiles de uso (`aa_000`) y regímenes de telemetría (`Complete / Moderate / Degraded`).
