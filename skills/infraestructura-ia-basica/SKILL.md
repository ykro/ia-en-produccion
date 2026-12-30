---
name: infraestructura-ia-basica
description: >-
  Audita un gateway o servicio de inferencia verificando límites de concurrencia
  con asyncio.Semaphore, timeout de espera, backpressure 503, rate limits 429 con Retry-After
  dinámico, cancelación de streams por TCP, métricas TTFT/TPOT/p95, presupuesto de VRAM y costos.
---

# Auditar concurrencia, métricas de inferencia y economía de serving

Antes de correr comandos, identifica el directorio del proyecto, el entorno Python activo y si `fastapi`, `uvicorn`, `httpx` y `pytest` están instalados (`python3 -c "import fastapi, uvicorn, httpx, pytest"`). Si falta alguna herramienta, reporta esa comprobación como `No comprobado` sin inventar resultados.

Este skill funciona en dos modos.

- **Modo 1 (Reto de Serving y Escala de Modelos).** Verifica el contrato exacto en `retos/infraestructura-ia-basica/` (`app/gateway.py`, `app/serving_lab.py`, `tests/test_serving.py`).
- **Modo 2 (Cualquier otro servicio o gateway de inferencia).** Localiza el servidor HTTP/streaming, los controles de concurrencia y rate limiting, los scripts de carga y el cálculo de VRAM o costos para comprobar garantías equivalentes.

## 1. Concurrencia, timeout de espera, backpressure, rate limits y cancelación

- Verifica que el servidor acote concurrencia con `asyncio.Semaphore` (o pool equivalente) antes de emitir cabeceras HTTP `200`, aplique un timeout de espera (`asyncio.wait_for`) y devuelva `503` con `Retry-After` cuando el queue se llena.
- Comprueba que exista rate limiting por `X-Api-Key` (en este proceso o en Redis si corres múltiples workers) devolviendo `429` con `Retry-After` calculado según la ventana restante, sin bloquear a otros tenants.
- Verifica que desconectar un stream SSE sobre TCP incremente `cancelled`, mantenga `completed == 0`, libere el semáforo (`in_flight == 0`, `queued == 0`) y permita atender una petición nueva con `200`. Comprueba también que un fallo al emitir cabeceras (`http.response.start`) no deje el semáforo bloqueado.
- En Modo 1, ejecuta:
  - `pytest -v tests/test_serving.py -k "rate_limit or backpressure or timeout or cancellation or send_fails"`

## 2. Métricas bajo carga (TTFT, TPOT, p95, throughput y fallos de stream)

- Comprueba que el load tester mida `TTFT` (`first_tok_at - req_start`), `TPOT` (`(last_tok_at - first_tok_at) / (tokens - 1)`), percentiles `p50`/`p95` y desglose de códigos `200`/`429`/`503`.
- Comprueba que un `event: error` o un stream cortado sin `done` no entren en los percentiles y hagan terminar el load tester con código distinto de `0`.
- En Modo 1, ejecuta:
  - `python3 app/serving_lab.py load-test --requests 16 --concurrency 8 --max-gateway-concurrency 4 --max-queue-waiters 4`
  - `python3 app/serving_lab.py load-test --requests 12 --concurrency 4 --rate-limit-per-min 2`

## 3. Presupuesto de VRAM, memory bandwidth y economía

- Verifica que el cálculo de VRAM use unidades consistentes (GB decimales `1e9` alineados con `GB/s`), incluya pesos por precisión (`fp16`, `int8`, `int4`), **KV cache** multiplicado por arquitectura y concurrencia, y margen del 15%, comparando **FP16 vs. INT4**.
- Verifica que la comparación económica calcule demanda promedio y pico en tokens de salida/s, routing por complejidad, descuento por prompt caching y réplicas necesarias bajo factor de pico.
- En Modo 1, ejecuta:
  - `python3 app/serving_lab.py vram-budget --params-b 8 --precision fp16 --seq-len 8192 --concurrency 8`
  - `python3 app/serving_lab.py vram-budget --params-b 8 --precision int4 --seq-len 8192 --concurrency 8`
  - `python3 app/serving_lab.py economics --monthly-requests 500000 --replica-output-tok-s 250 --peak-factor 2.5`
  - `pytest -v`

## 4. Formato obligatorio del reporte

Usa únicamente `Pasa`, `Falla` o `No comprobado` con evidencia de terminal.

| Comprobación | Comando ejecutado | Resultado | Evidencia o pendiente |
|---|---|---|---|
| Rate limit `429` con `Retry-After` dinámico y recuperación | `pytest -v -k rate_limit` + `load-test --rate-limit-per-min 2` | Pasa / Falla / No comprobado | `401`, `422`, `429` con `Retry-After` y `200` en otro tenant |
| Backpressure `503`, timeout y cancelación por TCP sin fuga | `pytest -v -k "backpressure or timeout or cancellation or send_fails"` | Pasa / Falla / No comprobado | `cancelled == 1`, `completed == 0`, `in_flight == 0`, petición posterior `200` |
| Load test (`TTFT`, `TPOT`, `p95`, errores excluidos) | `serving_lab.py load-test` + `pytest -v -k upstream_failure` | Pasa / Falla / No comprobado | Percentiles medidos y `stream_error` excluido |
| Presupuesto de VRAM (`FP16` vs. `INT4`) y bandwidth | `serving_lab.py vram-budget` (`fp16` y `int4`) | Pasa / Falla / No comprobado | `16.0 GB` / `18.75 tok/s` vs. `4.0 GB` / `75.0 tok/s` |
| Economía API vs. self-hosting y suite completa | `serving_lab.py economics` + `pytest -v` | Pasa / Falla / No comprobado | `required_avg_output_tok_s`, `cheapest_by_cost` y suite completa en verde |
