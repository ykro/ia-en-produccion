---
name: data-science-aplicado
description: >-
  Audita un pipeline analítico o experimento A/B verificando grano de joins en
  SQL, contratos de datos con cuarentena sin pérdida por nulos o NaN, paradoja
  de Simpson, Sample Ratio Mismatch (SRM) y reproducibilidad fuera de Jupyter.
---

# Auditar un análisis de datos y un A/B test

Antes de ejecutar comandos, identifica el directorio exacto del proyecto, el entorno virtual de Python y si `duckdb`, `polars` y `pytest` están disponibles (`python3 -c "import duckdb, polars, pytest"`). Si falta alguna herramienta, reporta ese punto como `No comprobado` sin inventar salidas.

Este skill funciona en dos modos.

- **Modo 1 (Reto de Data Pipelines y Experimentos).** Verifica el contrato exacto en `retos/data-science-aplicado/` (`app/generate_data.py`, `app/contracts.py`, `app/analytics_lab.py`, `tests/test_pipeline.py`).
- **Modo 2 (Cualquier otro análisis o experimento).** Localiza las consultas SQL, validaciones de entrada, scripts de transformación y pruebas estadísticas para comprobar garantías equivalentes.

## 1. Contratos de datos, tipos, `NaN` y cuarentena sin pérdida silenciosa

- Comprueba que el pipeline valide nombres de columnas, tipos compatibles, `is_finite()` sobre montos numéricos y `.fill_null(False)` sobre la máscara de validez para que valores `null` en columnas de catálogo (como `segment=None`) vayan a cuarentena y nunca desaparezcan.
- Verifica el invariante contable `total_raw == clean_rows + quarantined_rows + duplicates_removed`.
- En Modo 1:
  - `python3 app/analytics_lab.py generate --seed 42`
  - `python3 app/analytics_lab.py validate`

## 2. Grano de joins y prevención de fan-out en SQL

- Revisa que las consultas comparadas usen `LEFT JOIN` para aislar la multiplicación por fan-out sin perder órdenes sin artículos, y que la tabla detalle se pre-agregue por llave primaria (`GROUP BY order_id`) antes de sumar montos.
- En Modo 1:
  - `python3 app/analytics_lab.py fanout-check`

## 3. Segmentación contra paradoja de Simpson y auditoría de A/B test

- Comprueba que el detector de Simpson compare proporciones exactas, reconozca empates (`TIE`) y exija inversión estricta en todos los segmentos.
- Antes de interpretar un p-value de A/B test, verifica integridad (`experiment_id` único, `user_id` sin duplicados, `converted ∈ {0, 1}` sin nulos), corre la prueba chi-cuadrado de **Sample Ratio Mismatch (SRM)** retornando `INVALID_SRM` antes del z-test si `p_srm < 0.001`, y devuelve `INSUFFICIENT_SAMPLE` si falta muestra planificada.
- En Modo 1:
  - `python3 app/analytics_lab.py eda-cohorts`
  - `python3 app/analytics_lab.py sample-size --baseline 0.12 --mde-pp 2.0 --alpha 0.05 --power 0.80`
  - `python3 app/analytics_lab.py ab-test --file data/raw/ab_clean.parquet`
  - Verifica simultáneamente `returncode == 2` y `verdict == "INVALID_SRM"` sobre `data/raw/ab_srm.parquet`:
    - `OUT=$(python3 app/analytics_lab.py ab-test --file data/raw/ab_srm.parquet); RC=$?; test "$RC" -eq 2 && echo "$OUT" | grep -q '"INVALID_SRM"'`

## 4. Reproducibilidad fuera del notebook

- Confirma que la lógica repetible viva en módulos Python versionados con semilla fija, dependencias pinneadas (`requirements.txt`) y pruebas automatizadas en `pytest`.
- En Modo 1:
  - `pytest -v`

## 5. Formato obligatorio del reporte

Usa únicamente `Pasa`, `Falla` o `No comprobado` respaldado por salida de terminal:

| Comprobación | Comando ejecutado | Resultado | Evidencia o pendiente |
|---|---|---|---|
| Contratos, tipos, `NaN` y cuarentena | `analytics_lab.py validate` | Pasa / Falla / No comprobado | `total_raw == clean + quarantine + dups` |
| Integridad de grano (fan-out SQL) | `analytics_lab.py fanout-check` | Pasa / Falla / No comprobado | `grain_preserved: true` con `LEFT JOIN` |
| Segmentación y paradoja de Simpson | `analytics_lab.py eda-cohorts` | Pasa / Falla / No comprobado | Agregado vs. segmentos y manejo de `TIE` |
| A/B testing, SRM y muestra planificada | `analytics_lab.py ab-test` (`clean` y `srm`) | Pasa / Falla / No comprobado | `STATISTICALLY_SIGNIFICANT_GAIN` y `rc=2` + `INVALID_SRM` |
| Reproducibilidad y pruebas | `pytest -v` | Pasa / Falla / No comprobado | Suite completa en verde |
