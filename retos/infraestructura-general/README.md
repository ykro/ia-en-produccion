# Reto práctico · asistente-ia (Infraestructura General)

Servicio local en FastAPI, Postgres y Docker Compose (sin uso de nube) para el área de Infraestructura General de **IA en Producción**.

## 1. Preparar entorno local

Necesitas Docker (Desktop o Engine) y Python 3.12+ en tu máquina para correr `pytest`.

```bash
cd retos/infraestructura-general
cp -n .env.example .env
python3 -m venv .venv
source .venv/bin/activate
pip install pytest httpx
```

## 2. Levantar el stack y verificar salud

`--wait` espera hasta que los healthchecks de `db` y `api` pasen.

```bash
docker compose up --build -d --wait
curl -s http://127.0.0.1:8000/health
pytest -v
```

## 3. Probar caída y recovery de Postgres

Usa `;` antes de `docker compose start db` para asegurarte de levantar Postgres de nuevo aunque el test falle.

```bash
docker compose stop db
TEST_DB_DOWN=1 pytest -v tests/test_api.py::test_health_returns_503_when_db_down ; docker compose start db
curl -s http://127.0.0.1:8000/health
```

## 4. Practicar rollback entre dos tags locales

`docker-compose.yml` usa `image: asistente-ia:${APP_TAG:-v1}`.

```bash
# Construye y verifica v1
APP_TAG=v1 docker compose build api
APP_TAG=v1 docker compose up -d --no-build --wait

# Construye v2 (por ejemplo tras cambiar /health) y levántala
APP_TAG=v2 docker compose build api
APP_TAG=v2 docker compose up -d --no-build

# Vuelve a v1 sin reconstruir
APP_TAG=v1 docker compose up -d --no-build --wait
curl -s http://127.0.0.1:8000/health
```

## 5. Limpiar al terminar

```bash
docker compose down
```
