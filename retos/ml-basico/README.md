# Reto práctico · Machine Learning Básico

Pipeline reproducible de clasificación tabular desbalanceada en local con **scikit-learn** (probado en Python 3.12 y 3.13): usa un **split cronológico de 4 bloques** (`train <= 120`, `calibración 121..135`, `selección de umbral 136..150`, `test 151..180`), demuestra el impacto del **data leakage**, optimiza el **threshold exacto por costo de negocio**, audita **slices e intersecciones (`segment × channel`)** y estima costos de **ML clásico vs. routing híbrido con LLM**.

## 1. Preparar entorno local

```bash
cd retos/ml-basico
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

## 2. Ejecutar los tres experimentos reproducibles

Puedes usar valores por defecto o exportar las variables de `.env.example` (`ML_SEED`, `COST_FALSE_NEGATIVE_USD`, `COST_FALSE_POSITIVE_USD`). Los flags del CLI siempre tienen prioridad.

```bash
# 1. Split temporal en 4 bloques, baselines vs HistGradientBoosting, calibración, umbral y slices
python3 app/ml_lab.py train-eval --cost-fn 120 --cost-fp 12

# 2. Comparar pipeline limpio frente a una feature posterior al cierre (data leakage)
python3 app/ml_lab.py leakage-demo

# 3. Estimar gasto de inferencia y latencia local CPU para ML tabular + routing híbrido
python3 app/ml_lab.py ml-vs-llm --volume 1000000
```
