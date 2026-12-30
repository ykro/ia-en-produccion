# Reto práctico · Producto de IA (FDE y Data Engineer)

Kit local en Python estándar y `pytest` para ejecutar las decisiones críticas de Producto de IA sin gastar en nube.

- **`roi-check`** calcula ahorro neto mensual con `Decimal`, ROI porcentual y tasa máxima tolerable de error (`break_even_error_rate_pct`).
- **`rfc-lint`** verifica las 6 secciones obligatorias de un RFC técnico y exige al menos 2 métricas distintas con comparador y umbral numérico para cancelar.
- **`rbac-audit`** valida esquema estricto, normaliza grupos, detecta oversharing heredado (`all_employees`, `everyone`, `public`, `company_all`) sobre documentos `confidential` y comprueba aislamiento por departamento y región.
- **`pilot-eval`** valida telemetría estricta (sin IDs duplicados ni tipos corruptos), mide resolución útil con Wilson 95%, días consecutivos de latencia p95, adopción semanal, PII en correcciones humanas y soporta múltiples clientes mediante `--profile data/profiles/*.json`.

## 1. Preparar entorno local

```bash
cd retos/producto-para-fde
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

Si quieres cargar los umbrales de `.env`, expórtalos antes de correr el CLI.

```bash
cp .env.example .env
set -a && source .env && set +a
```

## 2. Ejecutar las cuatro auditorías

```bash
# 1. Ahorro neto y tasa máxima tolerable de error (2% pasa; 6% falla con rc=2)
python3 app/product_lab.py roi-check --monthly-tickets 12000 --human-cost 4.50 --automation-rate 0.55 --error-rate 0.02 --cost-per-error 90
python3 app/product_lab.py roi-check --monthly-tickets 12000 --human-cost 4.50 --automation-rate 0.55 --error-rate 0.06 --cost-per-error 90

# 2. Auditar el RFC técnico (secciones obligatorias y criterios medibles para cancelar)
python3 app/product_lab.py rfc-lint --file docs/rfc_asistente_soporte.md

# 3. Auditar permisos heredados antes de indexar (detecta DOC-HR-LEAK con rc=2)
python3 app/product_lab.py rbac-audit --file data/client_permissions.json

# 4. Evaluar telemetría del piloto con dos perfiles distintos de cliente sin bifurcar código
python3 app/product_lab.py pilot-eval --file data/pilot_logs.json --profile data/profiles/soporte_latam.json
python3 app/product_lab.py pilot-eval --file data/pilot_logs.json --profile data/profiles/fintech_us.json
```
