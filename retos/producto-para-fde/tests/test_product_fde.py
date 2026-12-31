import json
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest

from app.product_lab import (
    audit_legacy_rbac,
    evaluate_pilot_telemetry,
    evaluate_roi,
    lint_rfc_markdown,
    load_client_profile,
    wilson_ci_95,
)


def _make_healthy_rows(n: int = 120, crit_count: int = 2, resolved_count: int = 96, latency_ms: int = 950) -> list[dict]:
    days = ["2025-05-05", "2025-05-06", "2025-05-07", "2025-05-08", "2025-05-09"]
    return [
        {
            "ticket_id": f"H-{i:03d}",
            "date": days[i % len(days)],
            "agent_id": f"ag-{(i % 10) + 1:02d}",
            "resolved_useful": i < resolved_count,
            "critical_error": i < crit_count,
            "human_corrected": i < 3,
            "escalated": i >= resolved_count,
            "latency_ms": latency_ms + (i % 5) * 40,
            "cost_usd": 0.03,
            "correction_note": "Aclarar vigencia del descuento" if i < 3 else "",
        }
        for i in range(n)
    ]


def test_roi_check_decimal_precision_exact_breakeven_and_infeasible_case():
    good = evaluate_roi(
        monthly_tickets=12000,
        human_cost_per_ticket=4.50,
        automation_rate=0.55,
        error_rate=0.02,
        cost_per_error=90.0,
    )
    assert good["verdict"] == "POSITIVE_NET_SAVINGS"
    assert good["net_monthly_savings_usd"] == 14960.0
    assert good["break_even_error_rate_pct"] == 4.52
    assert good["roi_pct"] > 0

    bad = evaluate_roi(
        monthly_tickets=12000,
        human_cost_per_ticket=4.50,
        automation_rate=0.55,
        error_rate=0.06,
        cost_per_error=90.0,
    )
    assert bad["verdict"] == "NEGATIVE_NET_SAVINGS_DO_NOT_BUILD"
    assert bad["net_monthly_savings_usd"] == -8800.0

    # Equilibrio exacto sin error de punto flotante: gross=1000, infer=100, fixed=400 -> error=500 -> net=0.00
    exact_be = evaluate_roi(
        monthly_tickets=1000,
        human_cost_per_ticket=2.0,
        automation_rate=0.5,
        error_rate=0.1,
        cost_per_error=10.0,
        inference_cost_per_ticket=0.1,
        fixed_ops_monthly_usd=400.0,
    )
    assert exact_be["net_monthly_savings_usd"] == 0.0
    assert exact_be["verdict"] == "BREAK_EVEN"

    # Si los costos fijos ya superan el ahorro bruto, no existe equilibrio factible
    infeasible = evaluate_roi(
        monthly_tickets=100,
        human_cost_per_ticket=2.0,
        automation_rate=0.5,
        error_rate=0.0,
        cost_per_error=50.0,
        fixed_ops_monthly_usd=5000.0,
    )
    assert infeasible["break_even_error_rate_pct"] is None
    assert infeasible["verdict"] == "NEGATIVE_NET_SAVINGS_DO_NOT_BUILD"


def test_rfc_lint_requires_distinct_metrics_and_ignores_durations(tmp_path: Path):
    ok = lint_rfc_markdown(ROOT_DIR / "docs" / "rfc_asistente_soporte.md")
    assert ok["passed"] is True
    assert ok["missing_sections"] == []
    assert {"error_rate", "resolution_rate", "latency", "adoption"}.issubset(set(ok["distinct_metrics_found"]))

    # Solo duraciones (4 semanas, 3 días) sin métricas reales debe fallar
    only_durations = tmp_path / "durations.md"
    only_durations.write_text(
        "# RFC\n\n"
        "## Problema y baseline\nBase actual.\n\n"
        "## Fuera de alcance\nSin nómina.\n\n"
        "## Costo del error\n$90 por error.\n\n"
        "## RBAC y privacidad\nFiltros por departamento.\n\n"
        "## Criterios de cancelación\nEl piloto dura 4 semanas y se revisa cada 3 días con el cliente.\n\n"
        "## Dueño operativo y handover\nSoporte L1.\n",
        encoding="utf-8",
    )
    fail_dur = lint_rfc_markdown(only_durations)
    assert fail_dur["passed"] is False
    assert fail_dur["distinct_metrics_found"] == []

    # Una sola métrica repetida dos veces tampoco alcanza
    one_metric = tmp_path / "one_metric.md"
    one_metric.write_text(
        "# RFC\n\n"
        "## Problema y baseline\nBase.\n\n"
        "## Fuera de alcance\nSin pagos.\n\n"
        "## Costo del error\n$90.\n\n"
        "## RBAC y privacidad\nRBAC.\n\n"
        "## Criterios de cancelación\n- Error crítico superior al 3.0%.\n- Error crítico mayor al 2.5%.\n\n"
        "## Dueño operativo y handover\nOps.\n",
        encoding="utf-8",
    )
    fail_one = lint_rfc_markdown(one_metric)
    assert fail_one["passed"] is False
    assert fail_one["distinct_metrics_found"] == ["error_rate"]

    # Prefijo USD antes del número (ej. USD 0.05) también debe detectarse
    usd_prefix = tmp_path / "usd_prefix.md"
    usd_prefix.write_text(
        "# RFC\n\n"
        "## Problema y baseline\nBase.\n\n"
        "## Fuera de alcance\nSin pagos.\n\n"
        "## Costo del error\nUSD 90.\n\n"
        "## RBAC y privacidad\nRBAC.\n\n"
        "## Criterios de cancelación\n- Costo por ticket superior a USD 0.05.\n- Tasa de error crítico superior al 3.0%.\n\n"
        "## Dueño operativo y handover\nOps.\n",
        encoding="utf-8",
    )
    ok_usd = lint_rfc_markdown(usd_prefix)
    assert ok_usd["passed"] is True
    assert set(ok_usd["distinct_metrics_found"]) == {"cost", "error_rate"}


def test_rbac_audit_validates_schema_normalizes_groups_and_checks_regions(tmp_path: Path):
    res = audit_legacy_rbac(ROOT_DIR / "data" / "client_permissions.json")
    assert res["ready_for_ingestion"] is False
    assert len(res["oversharing_alerts"]) == 1
    assert res["oversharing_alerts"][0]["doc_id"] == "DOC-HR-LEAK"
    assert res["access_matrix"]["u-soporte-latam"] == ["DOC-SOP-01"]
    assert res["access_matrix"]["u-finanzas-us"] == ["DOC-FIN-99"]
    assert res["cross_department_leaks_after_guard"] == []

    # Inventario vacío o metadata faltante debe fallar en validación (nunca devolver ready=True)
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        audit_legacy_rbac(empty_file)

    missing_meta = tmp_path / "missing_meta.json"
    missing_meta.write_text(
        json.dumps(
            {
                "users": [{"user_id": "u1", "groups": ["g1"]}],
                "documents": [{"doc_id": "d1", "sensitivity": "confidential", "acl_groups": ["g1"]}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        audit_legacy_rbac(missing_meta)

    # Normalización de " PUBLIC " y " COMPANY_ALL " + aislamiento por región
    case_and_region = tmp_path / "case_region.json"
    case_and_region.write_text(
        json.dumps(
            {
                "users": [
                    {"user_id": "u-latam", "department": "finanzas", "region": "latam", "groups": ["finanzas_all", " PUBLIC "]},
                ],
                "documents": [
                    {"doc_id": "DOC-US-ONLY", "department": "finanzas", "region": "us", "sensitivity": "internal", "acl_groups": ["finanzas_all"]},
                    {"doc_id": "DOC-CONF-PUB", "department": "finanzas", "region": "latam", "sensitivity": "confidential", "acl_groups": [" PUBLIC ", " COMPANY_ALL "]},
                ],
            }
        ),
        encoding="utf-8",
    )
    checked = audit_legacy_rbac(case_and_region)
    assert checked["ready_for_ingestion"] is False
    assert checked["oversharing_alerts"][0]["exposed_via_groups"] == ["company_all", "public"]
    assert "DOC-US-ONLY" not in checked["access_matrix"]["u-latam"]

    # Al corregir el ACL del documento confidencial, queda listo para ingesta
    fixed_data = json.loads((ROOT_DIR / "data" / "client_permissions.json").read_text(encoding="utf-8"))
    fixed_data["documents"][2]["acl_groups"] = ["rrhh_privado"]
    fixed_file = tmp_path / "fixed_rbac.json"
    fixed_file.write_text(json.dumps(fixed_data), encoding="utf-8")
    clean = audit_legacy_rbac(fixed_file)
    assert clean["ready_for_ingestion"] is True
    assert clean["oversharing_alerts"] == []


def test_pilot_eval_rejects_corrupt_data_and_checks_all_rfc_gates(tmp_path: Path):
    # Muestra de ejemplo (10 tickets, 1 error crítico = 10%) -> pausa preventiva
    sample = evaluate_pilot_telemetry(ROOT_DIR / "data" / "pilot_logs.json", min_sample_size=100, eligible_agents=15)
    assert sample["decision"] == "PAUSE_PREVENTIVE_CRITICAL_ERRORS"
    assert sample["resolution_wilson_ci95_pct"] == wilson_ci_95(7, 10)
    assert sample["feedback_loop_candidates_count"] == 3
    assert all(c["status"] == "pending_review" for c in sample["feedback_loop_candidates"])

    # Tickets duplicados deben rechazarse
    dup_rows = _make_healthy_rows(5)
    dup_rows[1]["ticket_id"] = dup_rows[0]["ticket_id"]
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(json.dumps(dup_rows), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicado"):
        evaluate_pilot_telemetry(dup_path)

    # Booleanos falsificados como string ("false") deben rechazarse
    bad_bool = _make_healthy_rows(5)
    bad_bool[0]["resolved_useful"] = "false"
    bad_bool_path = tmp_path / "bad_bool.json"
    bad_bool_path.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="booleano"):
        evaluate_pilot_telemetry(bad_bool_path)

    # Muestra insuficiente sin errores críticos -> HOLD_INSUFFICIENT_SAMPLE
    small_clean = tmp_path / "small_clean.json"
    small_clean.write_text(json.dumps(_make_healthy_rows(40, crit_count=0, resolved_count=35)), encoding="utf-8")
    hold_sample = evaluate_pilot_telemetry(small_clean, min_sample_size=100, eligible_agents=15)
    assert hold_sample["decision"] == "HOLD_INSUFFICIENT_SAMPLE"

    # Latencia sostenida 3 días hábiles consecutivos (vie -> lun -> mar) -> HOLD_ITERATE
    consec_days = ["2025-05-09", "2025-05-12", "2025-05-13"]
    slow_rows = _make_healthy_rows(100, crit_count=1, resolved_count=80, latency_ms=2700)
    for idx, r in enumerate(slow_rows):
        r["date"] = consec_days[idx % 3]
    slow_path = tmp_path / "slow.json"
    slow_path.write_text(json.dumps(slow_rows), encoding="utf-8")
    hold_lat = evaluate_pilot_telemetry(slow_path, min_sample_size=100, eligible_agents=15)
    assert hold_lat["decision"] == "HOLD_ITERATE"
    assert hold_lat["max_consecutive_latency_breach_days"] == 3

    # Tres lunes aislados separados por semanas NO forman racha consecutiva de 3 días
    spaced_mondays = ["2025-05-05", "2025-05-12", "2025-05-19"]
    spaced_rows = _make_healthy_rows(100, crit_count=1, resolved_count=85, latency_ms=2700)
    for idx, r in enumerate(spaced_rows):
        r["date"] = spaced_mondays[idx % 3]
    spaced_path = tmp_path / "spaced.json"
    spaced_path.write_text(json.dumps(spaced_rows), encoding="utf-8")
    spaced_res = evaluate_pilot_telemetry(spaced_path, min_sample_size=100, eligible_agents=15)
    assert spaced_res["max_consecutive_latency_breach_days"] == 1

    # Adopción semanal < 40% (2 agentes distintos cada semana en 4 semanas = 8 acumulados, pero 13.3% semanal) -> HOLD_ITERATE
    weekly_low_rows = _make_healthy_rows(100, crit_count=0, resolved_count=90, latency_ms=900)
    four_weeks = ["2025-05-05", "2025-05-12", "2025-05-19", "2025-05-26"]
    for idx, r in enumerate(weekly_low_rows):
        w = idx % 4
        r["date"] = four_weeks[w]
        r["agent_id"] = f"ag-w{w}-{(idx // 4) % 2}"
    weekly_low_path = tmp_path / "weekly_low.json"
    weekly_low_path.write_text(json.dumps(weekly_low_rows), encoding="utf-8")
    hold_adopt = evaluate_pilot_telemetry(weekly_low_path, min_sample_size=100, eligible_agents=15)
    assert hold_adopt["decision"] == "HOLD_ITERATE"
    assert hold_adopt["adoption_rate_pct"] < 40.0

    # Sin eligible_agents o sin fechas -> HOLD_MISSING_DATA (nunca GO_SCALE)
    healthy_only = tmp_path / "healthy_no_elig.json"
    healthy_only.write_text(json.dumps(_make_healthy_rows(100, crit_count=0, resolved_count=90)), encoding="utf-8")
    missing_elig = evaluate_pilot_telemetry(healthy_only, min_sample_size=100, eligible_agents=None)
    assert missing_elig["decision"] == "HOLD_MISSING_DATA"

    # Fechas parciales con latencia alta en filas sin fecha -> no debe ocultar la brecha
    partial_date_rows = _make_healthy_rows(100, crit_count=0, resolved_count=90, latency_ms=9000)
    for r in partial_date_rows[1:]:
        r.pop("date")
    partial_date_rows[0]["latency_ms"] = 500
    partial_path = tmp_path / "partial_dates.json"
    partial_path.write_text(json.dumps(partial_date_rows), encoding="utf-8")
    partial_res = evaluate_pilot_telemetry(partial_path, min_sample_size=100, eligible_agents=15)
    assert partial_res["decision"] == "HOLD_ITERATE"

    # Perfil JSON incompleto o con booleano disfrazado de int debe rechazarse
    bad_prof = tmp_path / "bad_prof.json"
    bad_prof.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_client_profile(bad_prof)
    bool_prof = tmp_path / "bool_prof.json"
    raw_ok = json.loads((ROOT_DIR / "data" / "profiles" / "soporte_latam.json").read_text(encoding="utf-8"))
    raw_ok["min_sample_size"] = True
    bool_prof.write_text(json.dumps(raw_ok), encoding="utf-8")
    with pytest.raises(ValueError):
        load_client_profile(bool_prof)

    # PII en correction_note queda marcada como blocked_pii_detected y redactada del JSON final
    pii_rows = _make_healthy_rows(100, crit_count=1, resolved_count=85)
    pii_rows[0]["correction_note"] = "Contactar a ana.perez@cliente.com para reembolso"
    pii_path = tmp_path / "pii.json"
    pii_path.write_text(json.dumps(pii_rows), encoding="utf-8")
    pii_res = evaluate_pilot_telemetry(pii_path, min_sample_size=100, eligible_agents=15)
    assert "H-000" in pii_res["pii_flagged_feedback_tickets"]
    assert "ana.perez@cliente.com" not in json.dumps(pii_res)
    blocked_item = next(c for c in pii_res["feedback_loop_candidates"] if c["ticket_id"] == "H-000")
    assert blocked_item["status"] == "blocked_pii_detected"
    assert blocked_item["correction_note"] == "[REDACTADO POR PII DETECTADA]"

    # Misma telemetría sana evaluada con 2 perfiles JSON de cliente distintos (sin forks de código)
    healthy_path = tmp_path / "healthy_pilot.json"
    healthy_path.write_text(json.dumps(_make_healthy_rows(120, crit_count=2, resolved_count=96)), encoding="utf-8")
    prof_latam = load_client_profile(ROOT_DIR / "data" / "profiles" / "soporte_latam.json")
    prof_fintech = load_client_profile(ROOT_DIR / "data" / "profiles" / "fintech_us.json")

    res_latam = evaluate_pilot_telemetry(
        healthy_path,
        min_resolution_rate=prof_latam["min_resolution_rate"],
        max_critical_error_rate=prof_latam["max_critical_error_rate"],
        max_p95_latency_ms=prof_latam["max_p95_latency_ms"],
        min_sample_size=prof_latam["min_sample_size"],
        min_adoption_rate=prof_latam["min_adoption_rate"],
        eligible_agents=prof_latam["eligible_agents"],
        max_consecutive_latency_breach_days=prof_latam["max_consecutive_latency_breach_days"],
    )
    res_fintech = evaluate_pilot_telemetry(
        healthy_path,
        min_resolution_rate=prof_fintech["min_resolution_rate"],
        max_critical_error_rate=prof_fintech["max_critical_error_rate"],
        max_p95_latency_ms=prof_fintech["max_p95_latency_ms"],
        min_sample_size=prof_fintech["min_sample_size"],
        min_adoption_rate=prof_fintech["min_adoption_rate"],
        eligible_agents=prof_fintech["eligible_agents"],
        max_consecutive_latency_breach_days=prof_fintech["max_consecutive_latency_breach_days"],
    )
    # 2/120 = 1.67%: pasa en soporte-latam (max 3%) pero cancela en fintech-us (max 1%)
    assert res_latam["decision"] == "GO_SCALE"
    assert res_fintech["decision"] == "CANCEL_CRITICAL_ERRORS"


def test_cli_exit_codes_and_profiles():
    script = ROOT_DIR / "app" / "product_lab.py"
    rfc_ok = subprocess.run(
        [sys.executable, str(script), "rfc-lint"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(rfc_ok.stdout)["passed"] is True

    rbac_fail = subprocess.run(
        [sys.executable, str(script), "rbac-audit"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rbac_fail.returncode == 2
    assert json.loads(rbac_fail.stdout)["ready_for_ingestion"] is False

    pilot_prof = subprocess.run(
        [
            sys.executable,
            str(script),
            "pilot-eval",
            "--profile",
            str(ROOT_DIR / "data" / "profiles" / "soporte_latam.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pilot_prof.returncode == 2
    parsed = json.loads(pilot_prof.stdout)
    assert parsed["client_id"] == "soporte-latam"
    assert parsed["decision"] == "PAUSE_PREVENTIVE_CRITICAL_ERRORS"
