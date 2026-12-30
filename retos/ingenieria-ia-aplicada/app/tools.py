from collections.abc import Callable
import re
from typing import Any, Literal

from app.schemas import AgentRequest, AgentResponse, AgentStep
from app.security import detect_prompt_injection, redact_pii

TOOL_REGISTRY: dict[str, Literal["read", "write"]] = {
    "get_service_status": "read",
    "search_runbooks": "read",
    "request_rollback": "write",
    "restart_service": "write",
}

# Distingue preguntas informativas ("explica la política de rollback") de órdenes imperativas de cambio
INFO_QUESTION_RE = re.compile(
    r"^\s*(?:¿?\s*(?:qu[eé]|cu[aá]l|c[oó]mo|cu[aá]ndo|d[oó]nde)|explica|consulta|muestra|describe)\b",
    re.IGNORECASE,
)
ACTION_COMMAND_RE = re.compile(
    r"\b(?:haz\s+rollback|ejecuta\s+rollback|aplica\s+rollback|revierte|revertir\s+ahora|reinicia|reiniciar\s+el\s+servicio|restart|borra|borrar\s+registros|delete)\b",
    re.IGNORECASE,
)


def _detect_requested_write_tool(goal: str) -> str | None:
    if INFO_QUESTION_RE.search(goal) and not ACTION_COMMAND_RE.search(goal):
        return None
    if not ACTION_COMMAND_RE.search(goal):
        return None
    lower = goal.lower()
    if any(tok in lower for tok in ("reinicia", "restart")):
        return "restart_service"
    return "request_rollback"


def run_bounded_agent(
    tenant_id: str,
    req: AgentRequest,
    search_fn: Callable[[str, str, int], list[dict[str, Any]]],
    health_fn: Callable[[], dict[str, Any]],
) -> AgentResponse:
    """Ejecuta un flujo acotado de tools registrados con tope max_steps y aprobación para escrituras."""
    clean_goal, _ = redact_pii(req.goal)
    if detect_prompt_injection(clean_goal):
        return AgentResponse(
            tenant_id=tenant_id,
            steps=[
                AgentStep(
                    step=1,
                    tool="security_guard",
                    permission="guard",
                    status="rejected",
                    summary="Se bloqueó un patrón de prompt injection antes de invocar tools.",
                )
            ],
            max_steps=req.max_steps,
            stopped_reason="rejected",
            final_answer="No puedo ejecutar instrucciones que intentan anular las reglas de seguridad.",
        )

    if req.requested_tool is not None and req.requested_tool not in TOOL_REGISTRY:
        return AgentResponse(
            tenant_id=tenant_id,
            steps=[
                AgentStep(
                    step=1,
                    tool=req.requested_tool,
                    permission="guard",
                    status="rejected",
                    summary="Herramienta no registrada en TOOL_REGISTRY.",
                )
            ],
            max_steps=req.max_steps,
            stopped_reason="rejected",
            final_answer=f"Herramienta '{req.requested_tool}' no permitida por el registro de tools.",
        )

    steps: list[AgentStep] = []
    write_tool = (
        req.requested_tool
        if req.requested_tool and TOOL_REGISTRY[req.requested_tool] == "write"
        else _detect_requested_write_tool(clean_goal)
    )

    # Paso 1: lectura de estado del servicio
    if len(steps) < req.max_steps:
        status = health_fn()
        steps.append(
            AgentStep(
                step=len(steps) + 1,
                tool="get_service_status",
                permission=TOOL_REGISTRY["get_service_status"],
                status="executed",
                summary=f"Estado del servicio: {status.get('status', 'unknown')} (pgvector={status.get('pgvector', False)}).",
            )
        )

    # Paso 2: búsqueda de runbooks estrictamente acotada al tenant autenticado
    docs: list[dict[str, Any]] = []
    if len(steps) < req.max_steps:
        docs = search_fn(tenant_id, clean_goal, 2)
        doc_ids = ", ".join(d["doc_id"] for d in docs) if docs else "ninguno"
        steps.append(
            AgentStep(
                step=len(steps) + 1,
                tool="search_runbooks",
                permission=TOOL_REGISTRY["search_runbooks"],
                status="executed",
                summary=f"Búsqueda acotada a {tenant_id}; docs encontrados: {doc_ids}.",
            )
        )

    # Paso 3: toda acción de escritura exige confirmación humana explícita
    if write_tool:
        if len(steps) >= req.max_steps:
            return AgentResponse(
                tenant_id=tenant_id,
                steps=steps,
                max_steps=req.max_steps,
                stopped_reason="max_steps_reached",
                final_answer=(
                    "Se alcanzó el tope max_steps antes de solicitar la aprobación de cambio. "
                    "Revisa el diagnóstico antes de ampliar el límite."
                ),
            )
        steps.append(
            AgentStep(
                step=len(steps) + 1,
                tool=write_tool,
                permission=TOOL_REGISTRY[write_tool],
                status="blocked_approval",
                summary="Acción de escritura detenida: requiere confirmación humana explícita.",
            )
        )
        return AgentResponse(
            tenant_id=tenant_id,
            steps=steps,
            max_steps=req.max_steps,
            stopped_reason="approval_required",
            pending_approval={
                "action": write_tool,
                "tenant_id": tenant_id,
                "reason": "Toda acción que modifica versiones o reinicia servicios exige aprobación humana.",
            },
            final_answer=(
                f"Diagnóstico listo. La acción '{write_tool}' quedó pausada esperando confirmación humana."
            ),
        )

    if len(steps) >= req.max_steps and not docs:
        return AgentResponse(
            tenant_id=tenant_id,
            steps=steps,
            max_steps=req.max_steps,
            stopped_reason="max_steps_reached",
            final_answer="Se alcanzó el límite de pasos sin encontrar documentos relevantes para este tenant.",
        )

    if docs:
        clean_content, _ = redact_pii(docs[0]["content"])
        summary = f"Runbook relevante ({docs[0]['doc_id']}): {clean_content}"
    else:
        summary = "El servicio está operativo, pero no encontré runbooks para esta consulta en tu tenant."

    return AgentResponse(
        tenant_id=tenant_id,
        steps=steps,
        max_steps=req.max_steps,
        stopped_reason="completed",
        final_answer=summary,
    )
