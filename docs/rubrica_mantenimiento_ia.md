# Rúbrica de Evaluación — IA de Mantenimiento Industrial

| Criterio | Peso | Sobresaliente (9–10) | Aprobado (5–6) | Insuficiente (<5) |
|---|---:|---|---|---|
| **Calidad & MNAR** | 25% | Cuarentena `cd_000`, pasa `8/8` aserciones SQL y mide MNAR sin fuga. | Imputación simple sin análisis de ausencias. | Mezcla train/test al imputar. |
| **Optimización 50:1** | 25% | Usa Bayes `0.0196` y compara contra `0.50` y `check_all`. | Reporta solo accuracy/F1. | Ignora la asimetría de costes. |
| **Conformal & Shift** | 20% | Garantiza cobertura minoritaria `y=1` y mide shift `Q4`. | Solo curva ROC global. | Sin calibración probabilística. |
| **Equidad & Robustez** | 15% | Audita cuartiles, telemetría y estrés CAN-Bus. | Análisis parcial. | Sin pruebas de degradación. |
| **Reproducibilidad** | 15% | `pytest` verde + ledger SHA-256 + FastAPI/Docker. | Script manual ejecutable. | Resultados sin trazabilidad. |
