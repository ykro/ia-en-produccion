import argparse
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

BROAD_GROUPS = {"all_employees", "everyone", "public", "company_all"}
VALID_SENSITIVITIES = {"public", "internal", "confidential"}
REQUIRED_RFC_SECTIONS = [
    "problema y baseline",
    "fuera de alcance",
    "costo del error",
    "rbac y privacidad",
    "criterios de cancelacion",
    "dueno operativo y handover",
]

PII_PATTERNS = (
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"\b(?:\+?\d[\d\s-]{7,}\d)\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)

RFC_METRIC_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("error_rate", re.compile(r"error(?:es)?\s+cr[ií]tico", re.IGNORECASE)),
    ("resolution_rate", re.compile(r"resoluci[oó]n", re.IGNORECASE)),
    ("latency", re.compile(r"latencia|p95", re.IGNORECASE)),
    ("adoption", re.compile(r"adopci[oó]n", re.IGNORECASE)),
    ("cost", re.compile(r"costo|presupuesto|gasto", re.IGNORECASE)),
    ("abstention", re.compile(r"abstenci[oó]n", re.IGNORECASE)),
]
RFC_COMPARATOR_RE = re.compile(
    r"(?:>=|<=|>|<|\bsuperior\b|\binferior\b|\bmayor\b|\bmenor\b|\bdebajo\b|\bencima\b|\bexcede\b|\bsupera\b|\bm[ií]nim[oa]\b|\bm[aá]xim[oa]\b)",
    re.IGNORECASE,
)
RFC_VALUE_RE = re.compile(
    r"(?:(?:\$|usd)\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*(?:%|ms|s|usd|\$))(?!\w)",
    re.IGNORECASE,
)

REQUIRED_PROFILE_KEYS = {
    "client_id",
    "min_resolution_rate",
    "max_critical_error_rate",
    "max_p95_latency_ms",
    "min_sample_size",
    "min_adoption_rate",
    "eligible_agents",
    "max_consecutive_latency_breach_days",
}


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"El campo '{field_name}' debe ser un entero positivo (no booleano).")
    return value


def _is_next_business_or_calendar_day(prev_day: date, curr_day: date) -> bool:
    delta = (curr_day - prev_day).days
    if delta == 1:
        return True
    # Viernes -> Lunes (o sábado/domingo puenteando fin de semana)
    if prev_day.weekday() == 4 and delta == 3:
        return True
    return False


def _normalize_heading(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    no_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", no_accents.lower()).strip()


def _norm_token(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"El campo '{field_name}' debe ser un string no vacío.")
    return value.strip().lower()


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"El campo '{field_name}' debe ser un string no vacío.")
    return value.strip()


def _require_strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"El campo '{field_name}' debe ser booleano estricto (true/false).")
    return value


def _require_finite_non_negative(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"El campo '{field_name}' debe ser numérico.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0:
        raise ValueError(f"El campo '{field_name}' debe ser finito y >= 0.")
    return fval


def _has_pii(text: str) -> bool:
    return any(pat.search(text) for pat in PII_PATTERNS)


def _q_cents(amount: Decimal) -> Decimal:
    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(float(ordered[lo]), 2)
    return round(float(ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])), 2)


def wilson_ci_95(successes: int, total: int) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959964
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half) * 100, 1), round(min(1.0, center + half) * 100, 1)]


def evaluate_roi(
    monthly_tickets: int,
    human_cost_per_ticket: float,
    automation_rate: float,
    error_rate: float,
    cost_per_error: float,
    inference_cost_per_ticket: float = 0.03,
    fixed_ops_monthly_usd: float = 2500.0,
) -> dict[str, Any]:
    """Calcula ahorro neto mensual con precisión Decimal, ROI porcentual y tasa máxima tolerable de error."""
    if monthly_tickets <= 0 or human_cost_per_ticket <= 0 or cost_per_error <= 0:
        raise ValueError("monthly_tickets, human_cost_per_ticket y cost_per_error deben ser mayores a 0.")
    if not (0.0 <= automation_rate <= 1.0) or not (0.0 <= error_rate <= 1.0):
        raise ValueError("automation_rate y error_rate deben estar entre 0 y 1.")
    if inference_cost_per_ticket < 0 or fixed_ops_monthly_usd < 0:
        raise ValueError("Los costos de inferencia y operación no pueden ser negativos.")
    for val in (human_cost_per_ticket, automation_rate, error_rate, cost_per_error, inference_cost_per_ticket, fixed_ops_monthly_usd):
        if not math.isfinite(val):
            raise ValueError("Todos los parámetros económicos deben ser números finitos.")

    d_tickets = Decimal(str(monthly_tickets))
    d_human = Decimal(str(human_cost_per_ticket))
    d_auto_rate = Decimal(str(automation_rate))
    d_err_rate = Decimal(str(error_rate))
    d_err_cost = Decimal(str(cost_per_error))
    d_infer_cost = Decimal(str(inference_cost_per_ticket))
    d_fixed_ops = Decimal(str(fixed_ops_monthly_usd))

    automated = d_tickets * d_auto_rate
    gross_human_savings = automated * d_human
    inference_total = d_tickets * d_infer_cost
    error_cost_total = automated * d_err_rate * d_err_cost
    total_program_cost = inference_total + error_cost_total + d_fixed_ops
    net_exact = gross_human_savings - total_program_cost
    net_cents = _q_cents(net_exact)

    breakeven_err_pct: float | None = None
    if automated > 0:
        available_margin = gross_human_savings - inference_total - d_fixed_ops
        if available_margin >= 0:
            max_error_rate = available_margin / (automated * d_err_cost)
            if max_error_rate <= Decimal("1"):
                breakeven_err_pct = float(_q_cents(max_error_rate * Decimal("100")))
            else:
                breakeven_err_pct = 100.0
        else:
            breakeven_err_pct = None

    roi_pct: float | None = None
    if total_program_cost > 0:
        roi_pct = float(_q_cents((net_exact / total_program_cost) * Decimal("100")))

    if net_cents > Decimal("0.00"):
        verdict = "POSITIVE_NET_SAVINGS"
    elif net_cents == Decimal("0.00"):
        verdict = "BREAK_EVEN"
    else:
        verdict = "NEGATIVE_NET_SAVINGS_DO_NOT_BUILD"

    return {
        "monthly_tickets": monthly_tickets,
        "automated_tickets": float(automated.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)),
        "gross_human_savings_usd": float(_q_cents(gross_human_savings)),
        "inference_cost_usd": float(_q_cents(inference_total)),
        "error_cost_usd": float(_q_cents(error_cost_total)),
        "fixed_ops_monthly_usd": float(_q_cents(d_fixed_ops)),
        "total_program_cost_usd": float(_q_cents(total_program_cost)),
        "net_monthly_savings_usd": float(net_cents),
        "roi_pct": roi_pct,
        "roi_denominator": "inference_cost_usd + error_cost_usd + fixed_ops_monthly_usd",
        "break_even_error_rate_pct": breakeven_err_pct,
        "verdict": verdict,
    }


def lint_rfc_markdown(rfc_path: Path) -> dict[str, Any]:
    """Audita secciones obligatorias y al menos 2 criterios medibles con métrica distinta, comparador y valor."""
    text = rfc_path.read_text(encoding="utf-8")
    sections: dict[str, str] = {}
    current_key: str | None = None
    buffer: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            if current_key is not None:
                sections[current_key] = "\n".join(buffer).strip()
            current_key = _normalize_heading(line.removeprefix("## "))
            buffer = []
        elif current_key is not None:
            buffer.append(line)
    if current_key is not None:
        sections[current_key] = "\n".join(buffer).strip()

    missing = [sec for sec in REQUIRED_RFC_SECTIONS if sec not in sections or not sections[sec]]
    cancel_body = sections.get("criterios de cancelacion", "")

    matched_criteria: list[dict[str, str]] = []
    distinct_metrics: set[str] = set()
    for raw_line in cancel_body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        has_comp = RFC_COMPARATOR_RE.search(line)
        val_match = RFC_VALUE_RE.search(line)
        if not has_comp or not val_match:
            continue
        for metric_name, pat in RFC_METRIC_RULES:
            if pat.search(line):
                distinct_metrics.add(metric_name)
                matched_criteria.append(
                    {
                        "metric": metric_name,
                        "value": val_match.group(0).strip(),
                        "line": line.lstrip("-* ").strip(),
                    }
                )
                break

    passed = len(missing) == 0 and len(distinct_metrics) >= 2
    return {
        "file": str(rfc_path),
        "sections_found": sorted(sections.keys()),
        "missing_sections": missing,
        "distinct_metrics_found": sorted(distinct_metrics),
        "cancel_criteria_found": matched_criteria,
        "passed": passed,
    }


def audit_legacy_rbac(permissions_path: Path) -> dict[str, Any]:
    """Valida esquema estricto, detecta oversharing heredado y verifica aislamiento por departamento y región."""
    data = json.loads(permissions_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("El archivo de permisos debe ser un objeto JSON.")
    users_raw = data.get("users")
    docs_raw = data.get("documents")
    if not isinstance(users_raw, list) or not users_raw:
        raise ValueError("El inventario debe contener una lista no vacía en 'users'.")
    if not isinstance(docs_raw, list) or not docs_raw:
        raise ValueError("El inventario debe contener una lista no vacía en 'documents'.")

    users: list[dict[str, Any]] = []
    seen_users: set[str] = set()
    for idx, u in enumerate(users_raw):
        if not isinstance(u, dict):
            raise ValueError(f"users[{idx}] debe ser un objeto.")
        uid = _require_non_empty_str(u.get("user_id"), f"users[{idx}].user_id")
        uid_norm = uid.lower()
        if uid_norm in seen_users:
            raise ValueError(f"user_id duplicado: '{uid}'.")
        seen_users.add(uid_norm)
        dept = _norm_token(u.get("department"), f"users[{idx}].department")
        region = _norm_token(u.get("region"), f"users[{idx}].region")
        groups_raw = u.get("groups")
        if not isinstance(groups_raw, list) or not groups_raw:
            raise ValueError(f"users[{idx}].groups debe ser una lista no vacía de strings.")
        groups = {_norm_token(g, f"users[{idx}].groups") for g in groups_raw}
        users.append({"user_id": uid, "department": dept, "region": region, "groups": groups})

    docs: list[dict[str, Any]] = []
    seen_docs: set[str] = set()
    for idx, d in enumerate(docs_raw):
        if not isinstance(d, dict):
            raise ValueError(f"documents[{idx}] debe ser un objeto.")
        did = _require_non_empty_str(d.get("doc_id"), f"documents[{idx}].doc_id")
        did_norm = did.lower()
        if did_norm in seen_docs:
            raise ValueError(f"doc_id duplicado: '{did}'.")
        seen_docs.add(did_norm)
        dept = _norm_token(d.get("department"), f"documents[{idx}].department")
        region = _norm_token(d.get("region"), f"documents[{idx}].region")
        sensitivity = _norm_token(d.get("sensitivity"), f"documents[{idx}].sensitivity")
        if sensitivity not in VALID_SENSITIVITIES:
            raise ValueError(
                f"documents[{idx}].sensitivity inválida '{sensitivity}'. Usa {sorted(VALID_SENSITIVITIES)}."
            )
        acl_raw = d.get("acl_groups")
        if not isinstance(acl_raw, list) or not acl_raw:
            raise ValueError(f"documents[{idx}].acl_groups debe ser una lista no vacía de strings.")
        acl_groups = {_norm_token(g, f"documents[{idx}].acl_groups") for g in acl_raw}
        docs.append(
            {
                "doc_id": did,
                "department": dept,
                "region": region,
                "sensitivity": sensitivity,
                "acl_groups": acl_groups,
            }
        )

    oversharing_alerts: list[dict[str, Any]] = []
    for doc in docs:
        broad_overlap = sorted(doc["acl_groups"] & BROAD_GROUPS)
        if doc["sensitivity"] == "confidential" and broad_overlap:
            oversharing_alerts.append(
                {
                    "doc_id": doc["doc_id"],
                    "department": doc["department"],
                    "exposed_via_groups": broad_overlap,
                    "action": "Revocar grupo global antes de indexar el documento.",
                }
            )

    access_matrix: dict[str, list[str]] = {}
    cross_department_leaks: list[dict[str, str]] = []
    for user in users:
        allowed: list[str] = []
        for doc in docs:
            if not (user["groups"] & doc["acl_groups"]):
                continue
            if doc["sensitivity"] == "confidential" and doc["department"] != user["department"]:
                continue
            if doc["region"] not in ("global", user["region"]):
                continue
            allowed.append(doc["doc_id"])
            if doc["sensitivity"] != "public" and doc["department"] != user["department"]:
                cross_department_leaks.append(
                    {"user_id": user["user_id"], "doc_id": doc["doc_id"]}
                )
        access_matrix[user["user_id"]] = sorted(allowed)

    return {
        "users_checked": len(users),
        "documents_checked": len(docs),
        "oversharing_alerts": oversharing_alerts,
        "cross_department_leaks_after_guard": cross_department_leaks,
        "access_matrix": access_matrix,
        "ready_for_ingestion": len(oversharing_alerts) == 0 and len(cross_department_leaks) == 0,
    }


def load_client_profile(profile_path: Path) -> dict[str, Any]:
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("El perfil de cliente debe ser un objeto JSON.")
    keys = set(raw.keys())
    missing = sorted(REQUIRED_PROFILE_KEYS - keys)
    unknown = sorted(keys - REQUIRED_PROFILE_KEYS)
    if missing or unknown:
        raise ValueError(f"Perfil de cliente inválido. Faltan: {missing}; desconocidas: {unknown}.")
    client_id = _require_non_empty_str(raw["client_id"], "profile.client_id")
    min_res = _require_finite_non_negative(raw["min_resolution_rate"], "profile.min_resolution_rate")
    max_crit = _require_finite_non_negative(raw["max_critical_error_rate"], "profile.max_critical_error_rate")
    max_p95 = _require_finite_non_negative(raw["max_p95_latency_ms"], "profile.max_p95_latency_ms")
    min_adopt = _require_finite_non_negative(raw["min_adoption_rate"], "profile.min_adoption_rate")
    if not (0.0 <= min_res <= 1.0 and 0.0 <= max_crit <= 1.0 and 0.0 <= min_adopt <= 1.0 and max_p95 > 0):
        raise ValueError("Umbrales fuera de rango en perfil de cliente.")
    return {
        "client_id": client_id,
        "min_resolution_rate": min_res,
        "max_critical_error_rate": max_crit,
        "max_p95_latency_ms": max_p95,
        "min_sample_size": _require_positive_int(raw["min_sample_size"], "profile.min_sample_size"),
        "min_adoption_rate": min_adopt,
        "eligible_agents": _require_positive_int(raw["eligible_agents"], "profile.eligible_agents"),
        "max_consecutive_latency_breach_days": _require_positive_int(
            raw["max_consecutive_latency_breach_days"],
            "profile.max_consecutive_latency_breach_days",
        ),
    }


def evaluate_pilot_telemetry(
    logs_path: Path,
    min_resolution_rate: float | None = None,
    max_critical_error_rate: float | None = None,
    max_p95_latency_ms: float | None = None,
    min_sample_size: int = 100,
    min_adoption_rate: float | None = None,
    eligible_agents: int | None = None,
    max_consecutive_latency_breach_days: int = 3,
) -> dict[str, Any]:
    """Evalúa telemetría validada del piloto frente al RFC y revisa calidad/PII del feedback loop."""
    if min_resolution_rate is None:
        min_resolution_rate = float(os.getenv("MIN_RESOLUTION_RATE", "0.65"))
    if max_critical_error_rate is None:
        max_critical_error_rate = float(os.getenv("MAX_CRITICAL_ERROR_RATE", "0.03"))
    if max_p95_latency_ms is None:
        max_p95_latency_ms = float(os.getenv("MAX_P95_LATENCY_MS", "2500"))
    if min_adoption_rate is None:
        min_adoption_rate = float(os.getenv("MIN_ADOPTION_RATE", "0.40"))

    if isinstance(min_resolution_rate, bool) or not (math.isfinite(min_resolution_rate) and 0.0 <= min_resolution_rate <= 1.0):
        raise ValueError("min_resolution_rate debe estar entre 0 y 1.")
    if isinstance(max_critical_error_rate, bool) or not (math.isfinite(max_critical_error_rate) and 0.0 <= max_critical_error_rate <= 1.0):
        raise ValueError("max_critical_error_rate debe estar entre 0 y 1.")
    if isinstance(min_adoption_rate, bool) or not (math.isfinite(min_adoption_rate) and 0.0 <= min_adoption_rate <= 1.0):
        raise ValueError("min_adoption_rate debe estar entre 0 y 1.")
    if isinstance(max_p95_latency_ms, bool) or not (math.isfinite(max_p95_latency_ms) and max_p95_latency_ms > 0):
        raise ValueError("max_p95_latency_ms debe ser finito y mayor a 0.")
    _require_positive_int(min_sample_size, "min_sample_size")
    if eligible_agents is not None:
        _require_positive_int(eligible_agents, "eligible_agents")
    _require_positive_int(max_consecutive_latency_breach_days, "max_consecutive_latency_breach_days")

    rows = json.loads(logs_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("El archivo de logs del piloto debe ser una lista JSON no vacía.")

    seen_tickets: set[str] = set()
    resolved = 0
    critical_errors = 0
    latencies: list[float] = []
    costs: list[float] = []
    latencies_by_day: dict[date, list[float]] = {}
    agents_by_week: dict[tuple[int, int], set[str]] = {}
    active_agents: set[str] = set()
    missing_dates = 0
    missing_agents = 0
    feedback_candidates: list[dict[str, Any]] = []
    incomplete_feedback_tickets: list[str] = []
    pii_flagged_feedback_tickets: list[str] = []

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"rows[{idx}] debe ser un objeto JSON.")
        tid = _require_non_empty_str(row.get("ticket_id"), f"rows[{idx}].ticket_id")
        if tid in seen_tickets:
            raise ValueError(f"ticket_id duplicado en telemetría del piloto: '{tid}'.")
        seen_tickets.add(tid)

        is_resolved = _require_strict_bool(row.get("resolved_useful"), f"rows[{idx}].resolved_useful")
        is_critical = _require_strict_bool(row.get("critical_error"), f"rows[{idx}].critical_error")
        is_corrected = _require_strict_bool(row.get("human_corrected"), f"rows[{idx}].human_corrected")
        _require_strict_bool(row.get("escalated"), f"rows[{idx}].escalated")
        lat = _require_finite_non_negative(row.get("latency_ms"), f"rows[{idx}].latency_ms")
        cost = _require_finite_non_negative(row.get("cost_usd"), f"rows[{idx}].cost_usd")

        parsed_day: date | None = None
        if "date" in row and row["date"] is not None:
            day_str = _require_non_empty_str(row["date"], f"rows[{idx}].date")
            parsed_day = date.fromisoformat(day_str)
            latencies_by_day.setdefault(parsed_day, []).append(lat)
        else:
            missing_dates += 1

        parsed_agent: str | None = None
        if "agent_id" in row and row["agent_id"] is not None:
            parsed_agent = _require_non_empty_str(row["agent_id"], f"rows[{idx}].agent_id")
            active_agents.add(parsed_agent)
        else:
            missing_agents += 1

        if parsed_day is not None and parsed_agent is not None:
            iso = parsed_day.isocalendar()
            agents_by_week.setdefault((iso.year, iso.week), set()).add(parsed_agent)

        if is_resolved:
            resolved += 1
        if is_critical:
            critical_errors += 1
        latencies.append(lat)
        costs.append(cost)

        if is_corrected:
            note_raw = row.get("correction_note")
            note = note_raw.strip() if isinstance(note_raw, str) else ""
            if not note:
                incomplete_feedback_tickets.append(tid)
                status = "incomplete_note"
                pii_found = False
            else:
                pii_found = _has_pii(note)
                if pii_found:
                    pii_flagged_feedback_tickets.append(tid)
                    status = "blocked_pii_detected"
                else:
                    status = "pending_review"
            feedback_candidates.append(
                {
                    "ticket_id": tid,
                    "critical_error": is_critical,
                    "correction_note": "[REDACTADO POR PII DETECTADA]" if pii_found else note,
                    "pii_detected": pii_found,
                    "status": status,
                }
            )

    total = len(rows)
    res_rate = resolved / total
    crit_rate = critical_errors / total
    p95_lat = percentile(latencies, 95)

    max_consec_breach_days = 0
    if latencies_by_day and missing_dates == 0:
        current_streak = 0
        prev_breach_day: date | None = None
        for day_key in sorted(latencies_by_day):
            if percentile(latencies_by_day[day_key], 95) > max_p95_latency_ms:
                if prev_breach_day is not None and _is_next_business_or_calendar_day(prev_breach_day, day_key):
                    current_streak += 1
                else:
                    current_streak = 1
                prev_breach_day = day_key
                max_consec_breach_days = max(max_consec_breach_days, current_streak)
            else:
                current_streak = 0
                prev_breach_day = None

    missing_pilot_signals: list[str] = []
    if missing_dates > 0:
        missing_pilot_signals.append(f"Faltan fechas ('date') en {missing_dates} registros para evaluar rachas diarias y semanas.")
    if eligible_agents is None:
        missing_pilot_signals.append("Falta eligible_agents (pasa --profile o --eligible-agents) para evaluar adopción semanal.")
    if missing_agents > 0:
        missing_pilot_signals.append(f"Falta agent_id en {missing_agents} registros para evaluar adopción semanal.")

    adoption_rate: float | None = None
    if eligible_agents is not None and missing_dates == 0 and missing_agents == 0 and agents_by_week:
        weekly_rates = [min(1.0, len(ags) / eligible_agents) for ags in agents_by_week.values()]
        adoption_rate = min(weekly_rates)

    breaches: list[str] = []
    if crit_rate > max_critical_error_rate:
        breaches.append(
            f"critical_error_rate={round(crit_rate * 100, 2)}% supera máximo {round(max_critical_error_rate * 100, 2)}%"
        )
    if res_rate < min_resolution_rate:
        breaches.append(
            f"resolution_rate={round(res_rate * 100, 2)}% por debajo de mínimo {round(min_resolution_rate * 100, 2)}%"
        )
    if missing_dates == 0 and latencies_by_day:
        if max_consec_breach_days >= max_consecutive_latency_breach_days:
            breaches.append(
                f"p95_latency_ms>{max_p95_latency_ms} sostenido por {max_consec_breach_days} días hábiles consecutivos (límite {max_consecutive_latency_breach_days})"
            )
    elif p95_lat > max_p95_latency_ms:
        breaches.append(f"p95_latency_ms={p95_lat} supera máximo {max_p95_latency_ms}")

    if adoption_rate is not None and adoption_rate < min_adoption_rate:
        breaches.append(
            f"weekly_adoption_rate={round(adoption_rate * 100, 2)}% por debajo de mínimo {round(min_adoption_rate * 100, 2)}%"
        )

    if crit_rate > max_critical_error_rate:
        decision = "CANCEL_CRITICAL_ERRORS" if total >= min_sample_size else "PAUSE_PREVENTIVE_CRITICAL_ERRORS"
    elif total < min_sample_size:
        decision = "HOLD_INSUFFICIENT_SAMPLE"
    elif breaches:
        decision = "HOLD_ITERATE"
    elif missing_pilot_signals:
        decision = "HOLD_MISSING_DATA"
    else:
        decision = "GO_SCALE"

    return {
        "total_tickets": total,
        "min_sample_size": min_sample_size,
        "resolution_rate_pct": round(res_rate * 100, 2),
        "resolution_wilson_ci95_pct": wilson_ci_95(resolved, total),
        "decision_basis": "point_estimates_with_wilson_ci_for_uncertainty_context",
        "critical_error_rate_pct": round(crit_rate * 100, 2),
        "p95_latency_ms": p95_lat,
        "max_consecutive_latency_breach_days": max_consec_breach_days,
        "active_agents_count": len(active_agents),
        "adoption_rate_pct": round(adoption_rate * 100, 2) if adoption_rate is not None else None,
        "avg_cost_per_ticket_usd": round(sum(costs) / total, 4),
        "breaches": breaches,
        "missing_pilot_signals": missing_pilot_signals,
        "feedback_loop_candidates_count": len(feedback_candidates),
        "incomplete_feedback_tickets": incomplete_feedback_tickets,
        "pii_flagged_feedback_tickets": pii_flagged_feedback_tickets,
        "feedback_loop_candidates": feedback_candidates,
        "decision": decision,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Laboratorio local de Producto de IA y FDE")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_roi = sub.add_parser("roi-check")
    p_roi.add_argument("--monthly-tickets", type=int, default=12000)
    p_roi.add_argument("--human-cost", type=float, default=4.50)
    p_roi.add_argument("--automation-rate", type=float, default=0.55)
    p_roi.add_argument("--error-rate", type=float, default=0.02)
    p_roi.add_argument("--cost-per-error", type=float, default=90.0)
    p_roi.add_argument("--inference-cost", type=float, default=0.03)
    p_roi.add_argument("--fixed-ops", type=float, default=2500.0)

    p_rfc = sub.add_parser("rfc-lint")
    p_rfc.add_argument("--file", type=Path, default=ROOT_DIR / "docs" / "rfc_asistente_soporte.md")

    p_rbac = sub.add_parser("rbac-audit")
    p_rbac.add_argument("--file", type=Path, default=ROOT_DIR / "data" / "client_permissions.json")

    p_pilot = sub.add_parser("pilot-eval")
    p_pilot.add_argument("--file", type=Path, default=ROOT_DIR / "data" / "pilot_logs.json")
    p_pilot.add_argument("--profile", type=Path, default=None)
    p_pilot.add_argument("--min-sample", type=int, default=None)
    p_pilot.add_argument("--eligible-agents", type=int, default=None)

    args = parser.parse_args()
    if args.cmd == "roi-check":
        res = evaluate_roi(
            monthly_tickets=args.monthly_tickets,
            human_cost_per_ticket=args.human_cost,
            automation_rate=args.automation_rate,
            error_rate=args.error_rate,
            cost_per_error=args.cost_per_error,
            inference_cost_per_ticket=args.inference_cost,
            fixed_ops_monthly_usd=args.fixed_ops,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["verdict"] == "POSITIVE_NET_SAVINGS" else 2
    if args.cmd == "rfc-lint":
        res = lint_rfc_markdown(args.file)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["passed"] else 2
    if args.cmd == "rbac-audit":
        res = audit_legacy_rbac(args.file)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ready_for_ingestion"] else 2
    if args.cmd == "pilot-eval":
        kwargs: dict[str, Any] = {}
        profile_name: str | None = None
        if args.profile is not None:
            prof = load_client_profile(args.profile)
            profile_name = prof.get("client_id")
            for k in (
                "min_resolution_rate",
                "max_critical_error_rate",
                "max_p95_latency_ms",
                "min_sample_size",
                "min_adoption_rate",
                "eligible_agents",
                "max_consecutive_latency_breach_days",
            ):
                if k in prof:
                    kwargs[k] = prof[k]
        if args.min_sample is not None:
            kwargs["min_sample_size"] = args.min_sample
        if args.eligible_agents is not None:
            kwargs["eligible_agents"] = args.eligible_agents

        res = evaluate_pilot_telemetry(args.file, **kwargs)
        if profile_name:
            res["client_id"] = profile_name
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["decision"] == "GO_SCALE" else 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
