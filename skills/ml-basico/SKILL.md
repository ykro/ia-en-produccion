---
name: ml-basico
description: >-
  Audita un proyecto de ML tabular revisando splits cronológicos en 4 bloques sin
  data leakage, preprocesamiento dentro de Pipeline, baselines, Average Precision,
  calibración separada del umbral por costo y error analysis por slices e intersecciones.
---

# Revisar splits, leakage y métricas de un modelo ML

Antes de correr comandos, identifica el directorio del proyecto, el entorno Python activo y si `scikit-learn`, `scipy`, `numpy` y `pytest` están disponibles (`python3 -c "import sklearn, scipy, numpy, pytest"`). Si falta alguna herramienta, reporta esa comprobación como `No comprobado` sin inventar salidas.

Este skill funciona en dos modos.

- **Modo 1 (Reto de Machine Learning Básico).** Verifica el contrato exacto en `retos/ml-basico/` (`app/ml_lab.py`, `tests/test_ml_pipeline.py`, `requirements.txt`).
- **Modo 2 (Cualquier otro proyecto de ML tabular).** Localiza el código de split, preprocesamiento, entrenamiento, calibración y evaluación para comprobar garantías equivalentes.

## 1. Split cronológico en 4 bloques y prevención de data leakage

- Verifica orden temporal estricto sin solapamiento: `max(train.day) < min(cal.day) <= max(cal.day) < min(th_val.day) <= max(th_val.day) < min(test.day)`. Cuando el objetivo sea generalizar a cuentas nuevas, verifica además ausencia de IDs de cliente repetidos entre splits.
- Confirma que todo preprocesamiento (`StandardScaler`, imputadores, `OneHotEncoder`) viva dentro de un `sklearn.pipeline.Pipeline` ajustado exclusivamente sobre `train`.
- En Modo 1, ejecuta la prueba de split y la demostración de leakage:
  - `pytest -v tests/test_ml_pipeline.py -k "temporal_split or leakage"`
  - `python3 app/ml_lab.py leakage-demo`

## 2. Baselines, Average Precision (AP) y separación calibración vs. umbral

- Exige comparación explícita contra `DummyClassifier` y un baseline lineal usando **Average Precision (AP)** (`average_precision_score`), nunca solo `accuracy`.
- Verifica que la calibración (`CalibratedClassifierCV(FrozenEstimator(...))`) use un bloque distinto (`cal_idx`) al usado para buscar el umbral óptimo (`th_val_idx`), y que `test` permanezca intacto hasta la evaluación final.
- Verifica que el optimizador de umbral evalúe todos los candidatos exactos de `val_probs`, minimice el costo en `th_val` y reporte el delta observado en `test` (sin asumir ahorro garantizado si cambia la distribución).
- En Modo 1:
  - `python3 app/ml_lab.py train-eval --cost-fn 120 --cost-fp 12`

## 3. Error analysis por slices/intersecciones y comparación ML vs. LLM

- Revisa métricas por grupo individual e intersecciones (`segment × channel`), reportando `fn`, `fp`, `cost_usd`, `None` cuando falten positivos y advertencia cuando el soporte sea pequeño (`small_sample_warning`).
- En la comparación ML vs. LLM, exige supuestos de tarifa explícitos, banda ambigua que cubra el umbral operativo y medición de latencia local CPU.
- En Modo 1:
  - `python3 app/ml_lab.py ml-vs-llm --volume 1000000`
  - `pytest -v`

## 4. Formato obligatorio del reporte

Usa únicamente `Pasa`, `Falla` o `No comprobado` respaldado por evidencia de terminal:

| Comprobación | Comando ejecutado | Resultado | Evidencia o pendiente |
|---|---|---|---|
| Split cronológico en 4 bloques sin solapamiento | `pytest -v -k temporal_split` | Pasa / Falla / No comprobado | Orden estricto y cobertura de 3,000 filas |
| Prevención de data leakage (`Pipeline`) | `ml_lab.py leakage-demo` + inspección de `Pipeline` | Pasa / Falla / No comprobado | Inflación medida y preprocesador aislado |
| Baselines, Average Precision y calibración separada | `ml_lab.py train-eval` | Pasa / Falla / No comprobado | AP, Brier y bloques `cal` vs `th_val` |
| Umbral exacto por costo e intersecciones de slices | `pytest -v -k "threshold or slice"` | Pasa / Falla / No comprobado | Mínimo exacto en val, `startupxemail` y `None` sin positivos |
| Comparación ML vs. LLM y suite completa | `ml_lab.py ml-vs-llm` + `pytest -v` | Pasa / Falla / No comprobado | Banda cubre umbral, ms/1k en CPU y tests en verde |
