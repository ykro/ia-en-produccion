---
name: producto-para-fde
description: >-
  Audita un proyecto o RFC de producto de IA comprobando ahorro neto y costo del error,
  criterios numéricos de cancelación con métricas distintas, permisos RBAC heredados sin
  oversharing, telemetría de piloto con control de PII y runbook de handover.
---

# Auditar un RFC, métricas de producto y plan de piloto

Antes de ejecutar comandos, identifica el directorio del proyecto y verifica que Python 3 y `pytest` estén disponibles (`python3 -c "import pytest"`). Si falta una herramienta o un artefacto del proyecto, repórtalo como `No comprobado` sin inventar evidencia.

Este skill funciona en dos modos.

- **Modo 1 (Reto de Producto de IA).** Verifica el contrato exacto en `retos/producto-para-fde/` (`docs/rfc_asistente_soporte.md`, `docs/handover_runbook.md`, `data/client_permissions.json`, `data/pilot_logs.json`, `data/profiles/*.json`, `app/product_lab.py`, `tests/test_product_fde.py`).
- **Modo 2 (Cualquier otro proyecto de IA o cliente).** Localiza el RFC/Design Doc, el modelo económico, la matriz de permisos, los logs del piloto y el runbook operativo para comprobar garantías equivalentes.

## 1. Discovery, costo del error y ahorro neto

- Verifica que el proyecto cuantifique baseline humano, tasa de automatización esperada, costo por error crítico, gasto de inferencia y costos fijos de operación usando precisión exacta (`Decimal`).
- Confirma la tasa máxima tolerable de error (`break_even_error_rate_pct`) y el `roi_pct` con denominador explícito. Si el ahorro neto es negativo (`NEGATIVE_NET_SAVINGS_DO_NOT_BUILD`), no recomienda construir sin acotar el alcance.
- En Modo 1, ejecuta:
  - `python3 app/product_lab.py roi-check --monthly-tickets 12000 --human-cost 4.50 --automation-rate 0.55 --error-rate 0.02 --cost-per-error 90`

## 2. RFC técnico con alcance negativo y criterios numéricos para cancelar

- Comprueba que el RFC tenga las seis secciones obligatorias (**Problema y baseline**, **Fuera de alcance**, **Costo del error**, **RBAC y privacidad**, **Criterios de cancelación** y **Dueño operativo y handover**) y al menos dos criterios medibles sobre métricas distintas con comparador y valor numérico (excluyendo duraciones del piloto).
- En Modo 1, ejecuta:
  - `python3 app/product_lab.py rfc-lint --file docs/rfc_asistente_soporte.md`

## 3. Auditoría de permisos legacy (oversharing RBAC) antes de indexar

- Antes de ingestar documentos de un cliente, valida esquema completo (sin metadata faltante ni IDs duplicados), normaliza nombres de grupos y verifica que ningún documento `confidential` tenga grupos globales (`all_employees`, `everyone`, `public`, `company_all`), además de comprobar aislamiento por departamento y región.
- En Modo 1, confirma que `rbac-audit` detecta `DOC-HR-LEAK` y termina con `returncode == 2`:
  - `OUT=$(python3 app/product_lab.py rbac-audit --file data/client_permissions.json); RC=$?; test "$RC" -eq 2 && echo "$OUT" | grep -q '"DOC-HR-LEAK"'`

## 4. Evaluación del piloto, control de PII en feedback loop y runbook de handover

- Verifica que el piloto rechace IDs duplicados o tipos corruptos, reporte Wilson 95%, aplique la política en dos niveles del RFC (pausa preventiva `PAUSE_PREVENTIVE_CRITICAL_ERRORS` o cancelación `CANCEL_CRITICAL_ERRORS` por errores críticos, frente a `HOLD_ITERATE` por brechas operativas de resolución, latencia p95 consecutiva o adopción semanal), y detecte y redacte PII en las notas de `feedback_loop_candidates` antes de serializar el JSON (separando pendientes de revisión de casos aprobados).
- Verifica que el runbook defina dueño operativo, rollback P1 con `AI_ASSISTANT_ENABLED=false` (retornando a la cola humana) y cadencia semanal de revisión.
- En Modo 1, ejecuta:
  - `python3 app/product_lab.py pilot-eval --file data/pilot_logs.json --profile data/profiles/soporte_latam.json` (debe devolver `rc == 2` y `PAUSE_PREVENTIVE_CRITICAL_ERRORS`)
  - `pytest -v`

## 5. Formato obligatorio del reporte

Usa únicamente `Pasa`, `Falla` o `No comprobado` con evidencia de terminal.

| Comprobación | Comando ejecutado | Resultado | Evidencia o pendiente |
|---|---|---|---|
| Discovery, costo del error y break-even | `product_lab.py roi-check` | Pasa / Falla / No comprobado | Ahorro neto, ROI% y tasa máxima tolerable de error |
| RFC con fuera de alcance y métricas de cancelación | `product_lab.py rfc-lint` | Pasa / Falla / No comprobado | 6 secciones y >= 2 métricas distintas con umbral |
| Auditoría RBAC legacy y oversharing | `product_lab.py rbac-audit` (`rc=2` en leak) | Pasa / Falla / No comprobado | `DOC-HR-LEAK` detectado y 0 fugas tras guard |
| Piloto, perfiles y control de PII en feedback | `product_lab.py pilot-eval --profile ...` | Pasa / Falla / No comprobado | Decisión, Wilson 95%, PII check y candidatos revisables |
| Runbook de handover y suite completa | `docs/handover_runbook.md` + `pytest -v` | Pasa / Falla / No comprobado | Dueño, rollback `AI_ASSISTANT_ENABLED=false` y suite en verde |
