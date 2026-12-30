---
name: infraestructura-general
description: >-
  Audita un servicio backend de IA en Python (FastAPI, Docker Compose, Postgres,
  pydantic-settings, secrets, SSE, logs JSON, pytest y recovery) antes del
  deploy y entrega un reporte verificable por comando.
---

# Revisar un servicio de IA antes del deploy

Antes de ejecutar comandos, identifica el directorio exacto del proyecto, el archivo `docker-compose.yml` y qué containers ya estaban corriendo (`docker compose ps`) para restaurar ese estado al terminar. Corre estas comprobaciones únicamente sobre el proyecto local indicado y no sustituyas ningún comando por una revisión manual del diff.

Este skill funciona en dos modos.

- **Modo 1 (Reto de Infraestructura General).** Exige el contrato exacto del reto (`appuser`, `ia_prod`, `llm_runs`, `GET /health`, `POST /ask`, `tests/test_api.py`).
- **Modo 2 (Cualquier otro servicio local).** Descubre los nombres de servicio, endpoints, usuario non-root y base de datos del proyecto antes de evaluar propiedades equivalentes.

## 1. Secrets y env vars

- Confirma que `.env` esté en `.gitignore`, en `.dockerignore` y fuera del historial de Git (`git log --all -- .env` debe salir vacío).
- Revisa que `.env.example` traiga valores dummy locales sin keys de producción.
- Corre Gitleaks en historial y directorio usando `--redact` para no imprimir secrets en el reporte (`;` para ejecutar ambos aunque el primero falle):
  - `gitleaks git --redact . ; gitleaks dir --redact .`
- Verifica `SecretStr` y `hide_input_in_errors=True` en `Settings`. Prueba ambos casos de fallo sin `.env` montado (`DATABASE_URL` ausente y `DATABASE_URL=""`), confirmando exit code distinto de `0` sin exponer `MODEL_API_KEY` en stderr:
  - `docker compose run --rm --no-deps -e DATABASE_URL= -e MODEL_API_KEY=dummy-secret-check api python -c "import app.main"`
  - `docker compose run --rm --no-deps -e MODEL_API_KEY=dummy-secret-check api python -c "import os; os.environ.pop('DATABASE_URL', None); from app.main import Settings; Settings(_env_file=None)"`
- Confirma que ningún log ni response HTTP incluya API keys, tokens ni el header `Authorization`.

## 2. Containers, dependencias y aislamiento

- Verifica que `Dockerfile` use build multi-stage (separando `WORKDIR /build` de `/wheels` e instalando `/wheels/*.whl`), imagen base con versión fija (por ejemplo `python:3.12.8-slim` o digest `@sha256:...`) y dependencias pinneadas en `requirements.txt` o lockfile.
- Verifica que Postgres no reciba `MODEL_API_KEY`, que el puerto local esté publicado en `127.0.0.1` y que `docker-compose.yml` declare `healthcheck` en ambos servicios, `condition: service_healthy` y `stop_grace_period` mayor al `--timeout-graceful-shutdown` de Uvicorn (en el reto `25s` frente a `15s`).

## 3. Arranque, SSE, logs, persistencia, pytest y recovery

- Comprueba antes si `pytest`, `httpx` y `jq` están disponibles en el entorno (`command -v jq && python3 -c "import pytest, httpx"`). Si falta alguna herramienta, repórtala como `No comprobado` sin inventar resultados.
- Levanta el proyecto local esperando todos los healthchecks:
  - `docker compose up --build -d --wait`
- Confirma que el proceso del API no corra como `root`:
  - `docker compose exec api whoami` (en Modo 1 debe devolver `appuser`).
- Genera un `REQ_ID="audit-$(date +%s)"` único y comprueba `GET /health` (`200` + `X-Request-ID`) y `POST /ask` (`text/event-stream`, `X-Accel-Buffering: no`, JSON válido y `event: done`):
  - `curl -sS -D - -H "X-Request-ID: $REQ_ID" -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"user_id":"audit","prompt":"revisa healthcheck"}'`
- Verifica persistencia correlacionada consultando exactamente ese `REQ_ID` en Postgres:
  - `docker compose exec db psql -U postgres -d ia_prod -c "SELECT request_id, model, latency_ms FROM llm_runs WHERE request_id = '$REQ_ID';"`
- Corre los integration tests:
  - `pytest -v`
- Valida el esquema JSON de los logs del API usando `jq -s -e` (valida TODOS los registros del lote y acepta tanto logs HTTP como eventos de stream `ask_done` / `ask_stream_error`):
  - `docker compose logs --no-log-prefix api | grep '^{' | tail -n 10 | jq -s -e 'length > 0 and all(has("timestamp") and has("level") and has("request_id") and ((has("path") and has("status_code") and has("latency_ms")) or has("event")))'`
- Prueba caída y recovery de Postgres asegurando la recuperación con `;`:
  - `docker compose stop db`
  - `TEST_DB_DOWN=1 pytest -v tests/test_api.py::test_health_returns_503_when_db_down ; docker compose start db`
  - Espera a que `GET /health` vuelva a `200` y comprueba `"level": "error"` en el log del `503`.
- Al terminar, restaura el estado inicial de Compose (si el proyecto estaba apagado antes de la auditoría, corre `docker compose down`; si ya estaba levantado, déjalo sano).

## 4. Formato obligatorio del reporte

Usa solo tres estados (`Pasa`, `Falla` o `No comprobado`) con evidencia de terminal:

| Comprobación | Comando ejecutado | Resultado | Evidencia o pendiente |
|---|---|---|---|
| `.env` fuera de Git y Gitleaks (`--redact`) | `gitleaks git --redact . ; gitleaks dir --redact .` | Pasa / Falla / No comprobado | Output resumido sin secrets |
| Arranque con `DATABASE_URL` ausente y vacío | Comandos usados | Pasa / Falla / No comprobado | Exit code y verificación sin leak |
| Dockerfile, Compose y aislamiento | Inspección + `docker compose up --wait` | Pasa / Falla / No comprobado | Usuario, puertos, healthchecks |
| Usuario non-root | `docker compose exec api whoami` | Pasa / Falla / No comprobado | Usuario reportado |
| SSE + correlación en `llm_runs` | `curl` + `psql ... WHERE request_id = ...` | Pasa / Falla / No comprobado | Headers, `event: done` y fila en DB |
| Esquema JSON de logs (`jq -s -e`) | `grep '^{' ... \| jq -s -e '...'` | Pasa / Falla / No comprobado | Cantidad de líneas válidas |
| Integration tests | `pytest -v` | Pasa / Falla / No comprobado | Tests en verde |
| Caída y recovery de Postgres | `stop db` + test `503` + `start db` | Pasa / Falla / No comprobado | Status, tiempo `< 3s`, `level` y `200` final |
| Estado final de Compose | `docker compose ps` / `down` | Pasa / Falla / No comprobado | Estado restaurado |
