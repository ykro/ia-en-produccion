# Reto práctico · Data Pipelines y Experimentos

Pipeline reproducible en local con **DuckDB**, **Polars** y **Parquet** (sin uso de nube ni notebooks sueltos): valida contratos de datos con cuarentena explícita, detecta inflación por **fan-out** en joins SQL, expone la **paradoja de Simpson** por cohortes y audita un **A/B test** con chequeo previo de **Sample Ratio Mismatch (SRM)**.

## 1. Preparar entorno local

```bash
cd retos/data-science-aplicado
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

## 2. Ejecutar el pipeline reproducible paso a paso

```bash
# 1. Generar datasets reproducibles (seed fija)
python3 app/analytics_lab.py generate --seed 42

# 2. Aplicar contrato de datos (deduplicación + cuarentena de nulos y montos <= 0)
python3 app/analytics_lab.py validate

# 3. Comparar join con fan-out frente a CTE pre-agregado en DuckDB
python3 app/analytics_lab.py fanout-check

# 4. Detectar paradoja de Simpson segmentando por dispositivo
python3 app/analytics_lab.py eda-cohorts

# 5. Calcular tamaño de muestra y auditar dos A/B tests (limpio vs SRM)
python3 app/analytics_lab.py sample-size --baseline 0.12 --mde-pp 2.0
python3 app/analytics_lab.py ab-test --file data/raw/ab_clean.parquet
python3 app/analytics_lab.py ab-test --file data/raw/ab_srm.parquet
```

El último comando termina con código `2` (`INVALID_SRM`) porque el split observado (~58/42) viola el 50/50 esperado con `p < 0.001`.
