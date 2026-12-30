# RFC · Asistente de Soporte Nivel 1 (`asistente-soporte-fde`)

## Problema y baseline
Hoy el equipo de soporte atiende 12,000 tickets al mes con un tiempo medio de respuesta de 18 minutos y un costo operativo de $4.50 USD por ticket. El 62% corresponde a consultas repetitivas sobre políticas internas y códigos de error documentados.

## Fuera de alcance
- No aprobará reembolsos mayores a $50 USD ni modificará registros de facturación sin confirmación humana.
- No responderá preguntas sin cita verificable del repositorio autorizado del departamento.
- No se integrará con sistemas de nómina ni RRHH en esta fase.

## Costo del error
- Un error crítico (dar una política incorrecta o filtrar un documento ajeno) cuesta $90 USD entre compensación, retrabajo y riesgo contractual.
- Con $2,500 USD mensuales de operación fija, una tasa de automatización del 55% y costo de inferencia de $0.03 USD por ticket, el punto de equilibrio matemático está en 4.52% de error crítico. El cliente fija un límite operativo más conservador del 3.0%.

## RBAC y privacidad
- Todo documento se indexa con `department`, `region` y `sensitivity`.
- Los filtros de permisos se aplican antes de la búsqueda, prohibiendo grupos globales (`all_employees`, `everyone`, `public`, `company_all`) sobre documentos `confidential`.
- Toda corrección humana pasa por revisión de PII y aprobación del equipo antes de promoverse al golden dataset semanal.

## Criterios de cancelación
El piloto con 15 agentes durante 4 semanas se pausa de forma preventiva si aparecen errores críticos por encima del umbral durante el piloto, y se cancela o revierte formalmente al alcanzar 100 tickets evaluados si ocurre cualquiera de estas condiciones:
- Tasa de error crítico superior al 3.0%.
- Tasa de resolución útil inferior al 65% frente al baseline actual.
- Latencia p95 superior a 2,500 ms sostenida por 3 días hábiles consecutivos.
- Adopción semanal de los agentes piloto menor al 40%.

## Dueño operativo y handover
- Dueño tras el piloto. Equipo de Operaciones de Soporte (on-call rotativo L1/L2).
- Transferencia condicionada a completar `docs/handover_runbook.md`, alertas activas y revisión conjunta de los primeros 20 incidentes.
