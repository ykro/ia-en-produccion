---
name: como-funcionan-los-llms
description: >-
  Audita un golden dataset, un harness de evaluación de LLMs, el cálculo de
  tokens y KV cache, y los supuestos estadísticos (intervalo Wilson 95%,
  abstención y sesgos de LLM judge) entregando un reporte verificable por comando.
---

# Auditar un eval suite y supuestos sobre LLMs

Antes de correr comandos, identifica el directorio exacto del proyecto, qué entorno virtual Python usa y si `pytest` y `tiktoken` están instalados (`python3 -c "import pytest, tiktoken"`). Si falta alguna herramienta, repórtala como `No comprobado` sin inventar resultados ni sustituir comandos por lectura pasiva.

Este skill funciona en dos modos.

- **Modo 1 (Reto de Cómo funcionan los LLMs).** Verifica el contrato exacto en `retos/como-funcionan-los-llms/` (`evals/dataset.json`, `evals/docs.json`, `app/llm_lab.py`, `tests/test_evals.py`).
- **Modo 2 (Cualquier otro proyecto con LLMs).** Localiza el dataset de evaluación, los documentos de contexto, los scripts de métricas y el código que llama al modelo para comprobar propiedades equivalentes.

## 1. Golden dataset, aislamiento de respuestas y cobertura de abstención

- Verifica que el dataset de evaluación esté versionado en el repo con IDs únicos y al menos 30 casos en Modo 1.
- Comprueba que ni el baseline local ni el prompt enviado al LLM lean `expected_facts` o `must_abstain` del dataset (el modelo solo debe ver `prompt` y los documentos de contexto como `evals/docs.json`).
- Comprueba que existan casos explícitos fuera de alcance (`must_abstain: true` o equivalente) y que un muestreo con `--limit` incluya todas las categorías.
- En Modo 1, inspecciona el balance de categorías:
  - `python3 -c "import json; d=json.load(open('evals/dataset.json')); print('total:', len(d), 'abstention:', sum(1 for x in d if x.get('must_abstain')))"`

## 2. Tokens, contexto y presupuesto de KV cache

- Verifica que el proyecto mida tokens con un tokenizador explícito (`tiktoken`, `countTokens` de Gemini API o el tokenizador del modelo) sobre muestras en el idioma objetivo, sin aproximaciones fijas de palabras.
- Revisa los system prompts: comprueba que el contenido estático (`evals/docs.json` y reglas) esté al inicio y las variables dinámicas (fecha, `user_id`, pregunta) al final para no invalidar el prompt caching.
- En Modo 1, ejecuta los chequeos CLI de tokens y KV cache:
  - `python3 app/llm_lab.py tokens --es "Revisa la configuración de Postgres" --en "Check Postgres configuration"`
  - `python3 app/llm_lab.py kv-budget --tokens 16384 --concurrency 20`

## 3. Checks deterministas, LLM judge e incertidumbre Wilson 95%

- Confirma que los checks verificables por código (JSON válido, citas dentro de `allowed_doc_ids` en todas las categorías, lista de citas vacía al abstenerse, abstención obligatoria y falsas abstenciones) se ejecuten en Python antes de invocar un LLM judge.
- Si el proyecto usa LLM as a judge, comprueba rúbrica binaria (`PASS`/`FAIL`), mitigación de orden en comparaciones A/B y calibración (`precision`, `recall`, `false_passes`) contra etiquetas humanas.
- Comprueba que el reporte de evals incluya tamaño de muestra `N` e intervalo de confianza al 95% (Wilson o binomial exacto) y alerta explícitamente si alguien justifica un cambio de modelo con una diferencia menor al margen de error.
- En Modo 1, ejecuta el harness y la suite `pytest`:
  - `python3 app/llm_lab.py wilson --successes 40 --total 50`
  - `python3 app/llm_lab.py calibrate-judge --human 1,1,0,1,0 --judge 1,1,1,1,0`
  - `python3 app/llm_lab.py eval --dataset evals/dataset.json`
  - `pytest -v`
- Comprueba los dos casos negativos de abstención: un caso `must_abstain` que responde inventando debe fallar (`rc != 0`), y una abstención en un caso respondible (`check-abstention` sin `--must-abstain`) también debe fallar (`rc != 0`).

## 4. Formato obligatorio del reporte

Usa solo tres estados (`Pasa`, `Falla` o `No comprobado`) con evidencia de terminal:

| Comprobación | Comando ejecutado | Resultado | Evidencia o pendiente |
|---|---|---|---|
| Integridad, abstención y cero leaks de `expected_facts` | Conteo en `dataset.json` + revisión de `app/llm_lab.py` | Pasa / Falla / No comprobado | Total, categorías y aislamiento verificado |
| Tokenización ES vs. EN | `llm_lab.py tokens ...` | Pasa / Falla / No comprobado | Conteos y ratio medido |
| Presupuesto de KV cache y prefijo estable | `llm_lab.py kv-budget ...` + inspección de prompt | Pasa / Falla / No comprobado | MB/GB calculados y orden de prompt |
| Detección de alucinaciones, falsas abstenciones y citas | `pytest -v` / `check-abstention` | Pasa / Falla / No comprobado | Casos negativos fallando como se espera |
| Cálculo Wilson 95%, calibración y evals | `llm_lab.py wilson` + `calibrate-judge` + `eval` | Pasa / Falla / No comprobado | Tasa, `N`, intervalo 95% y fallos observados |
| Suite completa | `pytest -v` | Pasa / Falla / No comprobado | Tests en verde |
