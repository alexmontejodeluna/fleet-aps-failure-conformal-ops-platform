# Fuente de datos (UCI #421 — APS Failure at Scania Trucks)

- **URL oficial:** https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip
- **DOI:** `10.24432/C51S51` (CC BY 4.0)
- **Tamaño exacto:** `56,618,034` bytes (**excluido de Git** mediante `.gitignore` para mantener el repositorio ligero; `fleet-ai run` lo descarga y verifica automáticamente).
- **SHA-256 verificado:** `5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89`
- **Volumen real:** `76,000` ciclos de camiones pesados Scania (`60,000` train con `1,000` fallos `pos` = `1.667%` + `16,000` test oficial con `375` fallos `pos` = `2.344%`), `170` sensores anonimizados (`aa_000`..`eg_000`), **0 filas sintéticas**.
- **Matriz oficial IDA 2016:** `FP = €10` (inspección innecesaria), `FN = €500` (avería en carretera, asimetría `50:1`).
- **Nota de honestidad:** El nivel `Remote Diagnostics HITL` (`€2.50/camión`, `75%` captura / `15%` confirmación FP) es un **parámetro ilustrativo** para docencia y simulación de triaje.
