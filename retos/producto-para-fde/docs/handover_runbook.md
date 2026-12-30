# Runbook de Handover · Asistente de Soporte Nivel 1

## Dueño operativo y escalamiento
- **Dueño del servicio.** Operaciones de Soporte (`ops-soporte@ejemplo.local`).
- **Escalamiento L2 (ingeniería).** Guardia de Plataforma AI en menos de 30 minutos ante incidentes de permisos o tasa de error crítico superior al 3%.

## SLIs y alertas accionables
- **Latencia p95.** Alerta si supera `2,500 ms` durante 15 minutos continuos.
- **Tasa de abstención.** Alerta si sube más de 15 puntos porcentuales frente a la semana anterior.
- **Errores críticos o fugas RBAC.** Severidad P1. Pausar la automatización de inmediato con `AI_ASSISTANT_ENABLED=false` y devolver todos los tickets a la cola humana.

## Procedimiento de rollback
1. Ante un incidente P1 de permisos RBAC o error crítico, desactivar la capa de IA mediante `AI_ASSISTANT_ENABLED=false` (no usar cambio de `PROMPT_VERSION` para contener fugas de acceso).
2. Confirmar con un ticket de prueba que el tráfico nuevo entra directo a la cola humana sin bloqueo ni latencia adicional.
3. Revisar las correcciones con `human_corrected=true`, limpiar cualquier dato personal y aprobar los casos de regresión antes de reactivar.

## Cadencia semanal post-handover
- Cada martes (30 minutos), revisar las 10 correcciones humanas más frecuentes, clasificar causa raíz y promover al menos 3 casos revisados a la suite de regresión.
