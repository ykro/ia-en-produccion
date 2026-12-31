# Reto práctico · Serving y Escala de Modelos

Gateway asíncrono en **FastAPI** con `asyncio.Semaphore`, **timeout de espera en queue**, **backpressure con queue acotado (`503`)**, **rate limiting por `X-Api-Key` (`429` + `Retry-After` dinámico)**, **cancelación de streams SSE sobre TCP**, **load tester async** que mide **TTFT**, **TPOT**, **p95** y **throughput**, además de calculadoras de **VRAM + memory bandwidth** (en GB decimales) y **economía API vs. self-hosting con capacidad pico**.

Corre 100% en local sin GPU ni cuentas en la nube.

## 1. Preparar entorno local

```bash
cd retos/infraestructura-ia-basica
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

## 2. Ejecutar load test, presupuesto de VRAM y análisis económico

```bash
# 1. Load test concurrente sobre Uvicorn efímero midiendo TTFT, TPOT, p50/p95 y saturación 503
python3 app/serving_lab.py load-test --requests 20 --concurrency 10 --max-gateway-concurrency 4 --max-queue-waiters 2

# 2. Forzar rate limit 429 bajo carga concurrente
python3 app/serving_lab.py load-test --requests 12 --concurrency 4 --rate-limit-per-min 2

# 3. Comparar VRAM y techo de tokens/s en decode entre FP16 e INT4 (8B en GPU de 24 GB, 300 GB/s)
python3 app/serving_lab.py vram-budget --params-b 8 --precision fp16 --seq-len 8192 --concurrency 8 --gpu-vram-gb 24 --gpu-bandwidth-gb-s 300
python3 app/serving_lab.py vram-budget --params-b 8 --precision int4 --seq-len 8192 --concurrency 8 --gpu-vram-gb 24 --gpu-bandwidth-gb-s 300

# 4. Calcular break-even y demanda de salida entre API optimizada y GPU dedicada
python3 app/serving_lab.py economics --monthly-requests 500000 --gpu-hourly-usd 1.10 --gpu-replicas 2 --replica-output-tok-s 250 --peak-factor 2.5
```

## 3. Opcional · levantar el gateway en vivo con Uvicorn

Abre el servidor en una terminal y corre el load test en una segunda terminal con el mismo entorno virtual activado (`source .venv/bin/activate`):

```bash
# Terminal 1
uvicorn app.gateway:app --host 127.0.0.1 --port 8000

# Terminal 2 (con .venv activo en retos/infraestructura-ia-basica)
python3 app/serving_lab.py load-test --base-url http://127.0.0.1:8000 --requests 16 --concurrency 8
```
