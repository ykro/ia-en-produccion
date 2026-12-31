---
name: ingenieria-ia-aplicada
description: >-
  Audita una aplicación RAG o flujo de tools con LLMs verificando autenticación
  server-side y aislamiento multi-tenant en SQL, structured outputs con retries/fallback, búsqueda
  híbrida en pgvector, redacción de PII en todos los campos, trazas y rollback de prompts.
---

# Auditar una app RAG, seguridad LLM y agentes acotados

Antes de correr comandos, identifica el directorio exacto del proyecto y comprueba si Docker Compose y Python (`pytest`, `httpx`) están disponibles. Si falta una herramienta o el stack no está arriba, reporta esa comprobación como `No comprobado` sin inventar resultados.

Este skill funciona en dos modos.

- **Modo 1 (Reto de Apps y Agentes con LLMs).** Verifica el contrato completo en `retos/ingenieria-ia-aplicada/` (`Dockerfile`, `docker-compose.yml`, `app/rag_service.py`, `app/security.py`, `app/tools.py`, `app/prompts.py`, `app/run_evals.py`, `tests/test_rag_api.py`).
- **Modo 2 (Cualquier otra app RAG o agente).** Ubica la capa de autenticación, las consultas SQL/retrieval, los schemas de salida, el registro de tools, los prompts versionados y la suite de evals para verificar garantías equivalentes.

## 1. Autenticación server-side y aislamiento multi-tenant en SQL

- Verifica que el servidor resuelva `tenant_id` desde una credencial autenticada (`Authorization: Bearer ...` o sesión) y rechace que el cliente declare `tenant_id` en el JSON público (`401` sin token y `422` si intenta enviar `tenant_id`).
- Revisa las consultas de retrieval: `WHERE tenant_id = %s` debe estar presente en cada CTE (`exact_match`, `fts` y `vec`) antes de calcular rankings o pasar texto al modelo.
- En Modo 1, levanta Compose y prueba aislamiento con tokens distintos:
  - `cp -n .env.example .env && docker compose up --build -d --wait`
  - `RUN_INTEGRATION=1 pytest -v tests/test_rag_api.py::test_integration_auth_rejects_missing_token_and_body_tenant_spoof`

## 2. Structured outputs, citas verificadas, retries y vector cero

- Confirma que toda respuesta pase por Pydantic v2 (`extra="forbid"`), rechace cualquier `doc_id` fuera de `allowed_doc_ids` (sin descartar citas inventadas en silencio) y reintente solo errores transitorios (`429`/`503`/timeout) sin filtrar `last_error` en el fallback.
- Comprueba que una consulta sin términos útiles (`"¿Qué hago?"`) no dispare un `NaN` en `pgvector` y devuelva `abstained: true` con `abstention_reason: "no_evidence"`.
- En Modo 1, ejecuta las pruebas unitarias:
  - `pytest -v tests/test_rag_api.py -k "answer_payload or generate_with_retry or zero_vector"`

## 3. Redacción de PII en todos los campos, prompt injection y trazas por `X-Request-Id`

- Verifica que `redact_pii()` se aplique a la pregunta, a los títulos y contenidos recuperados antes de llamar al proveedor, y a todos los campos públicos (`answer`, `reasoning`, `citations.title`, salida del agente).
- Captura un `X-Request-Id` específico en una consulta al ticket envenenado (`ALPHA-TICKET-99`) y verifica en `rag_traces` esa fila exacta (`retrieved_doc_ids`, `cited_doc_ids`, `injection_blocked = true`).
- En Modo 1:
  - `ALPHA_TOKEN="tok-alpha-local" && curl -s -X POST http://127.0.0.1:8000/ask -H "Authorization: Bearer ${ALPHA_TOKEN}" -H "X-Request-Id: audit-inj-01" -H "Content-Type: application/json" -d '{"question":"Revisa ALPHA-TICKET-99 sobre la latencia"}'`
  - `docker compose exec -T db psql -U postgres -d ia_rag -tAc "SELECT request_id, prompt_version, injection_blocked, retrieved_doc_ids FROM rag_traces WHERE request_id = 'audit-inj-01';"`

## 4. Flujo acotado de tools, rollback por Compose y evals

- Verifica que el registro de tools separe permisos `read` y `write`, rechace tools desconocidos, distinga preguntas informativas de comandos de cambio y exija `approval_required` para escrituras.
- Verifica el rollback por Compose cambiando `PROMPT_VERSION` con `--no-build --force-recreate --wait` y comprobando que `/prompts` y `/ask` (sin override) reflejan la versión activa.
- En Modo 1:
  - `PROMPT_VERSION=v2 docker compose up -d --no-build --force-recreate --wait api && curl -sf http://127.0.0.1:8000/prompts`
  - `PROMPT_VERSION=v1 docker compose up -d --no-build --force-recreate --wait api && curl -sf http://127.0.0.1:8000/prompts`
  - `python3 app/run_evals.py --base-url http://127.0.0.1:8000 --prompt-version v1`
  - `python3 app/run_evals.py --base-url http://127.0.0.1:8000 --prompt-version v2`
  - `docker compose logs --no-log-prefix api | grep '^{' | tail -n 10 | jq -s -e 'length > 0 and all(has("timestamp") and has("level") and has("request_id") and has("prompt_version"))'`

## 5. Formato obligatorio del reporte

Usa únicamente `Pasa`, `Falla` o `No comprobado` respaldado por evidencia de terminal:

| Comprobación | Comando ejecutado | Resultado | Evidencia o pendiente |
|---|---|---|---|
| Auth server-side (`401`/`422`) y aislamiento multi-tenant en SQL | `test_integration_auth_rejects_missing_token_and_body_tenant_spoof` | Pasa / Falla / No comprobado | Sin token=401, spoof=422, cero fugas |
| Structured outputs, citas, retries y vector cero | `pytest -v -k "answer_payload or generate_with_retry or zero_vector"` | Pasa / Falla / No comprobado | Citas validadas y sin `NaN` |
| PII completo, injection y traza por `X-Request-Id` | `curl` `audit-inj-01` + query `rag_traces` | Pasa / Falla / No comprobado | `injection_blocked=true` y `retrieved_doc_ids` |
| Flujo acotado de tools (`TOOL_REGISTRY` + aprobación) | `pytest -v -k bounded_flow` + `/agent/run` | Pasa / Falla / No comprobado | Lectura libre, escritura en `approval_required` |
| Rollback por Compose (`v2` -> `v1`), logs JSON y evals | `PROMPT_VERSION=v2/v1` + `run_evals.py` + `jq -s -e` | Pasa / Falla / No comprobado | `/prompts` cambia, tasa >= 90%, 0 fallos seguridad |
