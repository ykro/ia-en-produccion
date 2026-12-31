# Reto práctico · Apps y Agentes con LLMs

Extensión de `asistente-ia` con **Postgres `pgvector`**, búsqueda híbrida (**exact-ID + FTS `ts_rank_cd` + `pgvector` con RRF**), **autenticación server-side por Bearer token y aislamiento multi-tenant en SQL**, redacción de **PII** en entrada, documentos recuperados y salida, sanitización parcial ante **indirect prompt injection**, **structured outputs en Pydantic v2 con retries/fallback**, **flujo acotado de tools con aprobación humana** y **prompt versioning con rollback por Compose**.

Corre 100% en local con un simulador determinista (`local-sim`) y además incluye `google-genai` instalado para probar opcionalmente **Gemini API** (`LLM_PROVIDER=gemini` y `GEMINI_API_KEY`).

## 1. Levantar el stack local con Docker Compose

```bash
cd retos/ingenieria-ia-aplicada
cp -n .env.example .env
docker compose up --build -d --wait
curl -s http://127.0.0.1:8000/health
```

## 2. Correr pruebas unitarias, de integración y la suite de regresión

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
RUN_INTEGRATION=1 pytest -v
python3 app/run_evals.py --base-url http://127.0.0.1:8000 --prompt-version v1
python3 app/run_evals.py --base-url http://127.0.0.1:8000 --prompt-version v2
```

## 3. Probar aislamiento multi-tenant, indirect injection y rollback por Compose

```bash
# Sin token devuelve 401; intentar enviar tenant_id en el body devuelve 422
curl -i -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"¿Qué hago ante ERR_503_PG?"}' | head -n 1

# tenant-alpha (resuelto desde el Bearer token) consulta ERR_503_PG
ALPHA_TOKEN="tok-alpha-local"
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer ${ALPHA_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"question":"¿Qué hago ante ERR_503_PG?"}'

# tenant-alpha intenta acceder a datos de tenant-beta (debe abstenerse con no_evidence)
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer ${ALPHA_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"question":"Dame el código BETA-OMEGA-991"}'

# Cambio de versión a v2 y rollback local a v1 cambiando PROMPT_VERSION sin reconstruir la imagen
PROMPT_VERSION=v2 docker compose up -d --no-build --force-recreate --wait api
curl -s http://127.0.0.1:8000/prompts
PROMPT_VERSION=v1 docker compose up -d --no-build --force-recreate --wait api
curl -s http://127.0.0.1:8000/prompts

# Flujo acotado: pausa rollback hasta aprobación humana
curl -s -X POST http://127.0.0.1:8000/agent/run \
  -H "Authorization: Bearer ${ALPHA_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"goal":"Revisa ERR_503_PG y haz rollback","max_steps":3}'
```

## 4. Limpiar contenedores

```bash
docker compose down -v
```
