# Reto práctico · Harness de tokens, KV cache y evals (Cómo funcionan los LLMs)

Laboratorio y harness de evaluación en Python para `asistente-ia`, ejecutable en tu laptop sin GPU ni cuentas pagas (con soporte opcional para la capa gratuita de Gemini API vía `GEMINI_API_KEY`).

## 1. Preparar entorno local

Necesitas Python 3.12+ en tu máquina. La primera vez que corres `tiktoken`, descarga y cachea en local el archivo BPE `o200k_base`.

```bash
cd retos/como-funcionan-los-llms
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Probar tokens, KV cache, calibración de judge e intervalo Wilson

```bash
python3 app/llm_lab.py tokens \
  --es "Revisa la configuración de Postgres y aplica rollback si sube 5xx." \
  --en "Check Postgres configuration and apply rollback if 5xx spikes."

python3 app/llm_lab.py kv-budget --tokens 16384 --concurrency 20
python3 app/llm_lab.py wilson --successes 40 --total 50
python3 app/llm_lab.py calibrate-judge --human 1,1,0,1,0,0,1,0,1,1 --judge 1,1,1,1,0,0,1,0,0,1
```

## 3. Correr el baseline de retrieval local (30 casos) y tests

El baseline local recupera sobre `evals/docs.json` usando char n-grams + similitud coseno sin tocar `expected_facts` ni `must_abstain`.

```bash
python3 app/llm_lab.py eval --dataset evals/dataset.json
pytest -v
```

## 4. Extensión opcional con Gemini API (capa gratuita)

`--limit 6` toma una muestra estratificada que incluye casos `ops`, `citations` y `abstention`, enviando `evals/docs.json` como prefijo estático cacheable (sin filtrar `expected_facts`).

```bash
cp -n .env.example .env
# Agrega tu GEMINI_API_KEY en .env
pip install google-genai==1.7.0
python3 app/llm_lab.py eval --dataset evals/dataset.json --provider gemini --limit 6
```
