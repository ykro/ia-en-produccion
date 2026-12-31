import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest

from app.llm_lab import (
    char_ngram_vector,
    compare_token_cost,
    cosine_similarity,
    estimate_kv_cache_gb,
    evaluate_case,
    judge_calibration,
    load_docs,
    main,
    run_eval,
    stratified_slice,
    wilson_interval,
)

DATASET_PATH = ROOT_DIR / "evals" / "dataset.json"
DOCS_PATH = ROOT_DIR / "evals" / "docs.json"


def test_spanish_uses_more_tokens_than_english():
    res = compare_token_cost(
        "Revisa la configuración de Postgres y aplica rollback si sube 5xx.",
        "Check Postgres configuration and apply rollback if 5xx spikes.",
    )
    assert res["es_tokens"] > res["en_tokens"]
    assert res["ratio_es_vs_en"] > 1.0


def test_cosine_similarity_bounds_and_order():
    v_a = char_ngram_vector("postgres connection pool timeout")
    v_b = char_ngram_vector("postgres connection pool statement timeout")
    v_c = char_ngram_vector("receta de café con cardamomo")
    sim_close = cosine_similarity(v_a, v_b)
    sim_far = cosine_similarity(v_a, v_c)
    assert 0.0 <= sim_far < sim_close <= 1.0


def test_kv_cache_scales_with_concurrency():
    one = estimate_kv_cache_gb(tokens=8192, concurrency=1)
    ten = estimate_kv_cache_gb(tokens=8192, concurrency=10)
    assert one["per_request_mb"] > 0
    assert ten["total_gb"] == pytest.approx(one["total_gb"] * 10, rel=0.02)


def test_wilson_interval_40_of_50():
    ci = wilson_interval(40, 50)
    assert ci["rate_pct"] == 80.0
    assert 66.0 <= ci["ci95_low_pct"] <= 68.0
    assert 88.0 <= ci["ci95_high_pct"] <= 90.0
    assert 10.0 <= ci["half_width_pct"] <= 12.0


def test_judge_calibration_reports_precision_and_recall():
    cal = judge_calibration(
        [True, True, False, True, False],
        [True, False, True, True, False],
    )
    assert cal["precision"] == pytest.approx(0.667, abs=0.002)
    assert cal["recall"] == pytest.approx(0.667, abs=0.002)
    assert cal["false_passes"] == 1
    assert cal["false_fails"] == 1


def test_hallucination_on_abstention_case_fails():
    case = {
        "id": "abs-test",
        "category": "abstention",
        "prompt": "¿Cuál es la política VIP?",
        "expected_facts": [],
        "allowed_doc_ids": ["doc-health"],
        "must_abstain": True,
    }
    hallucinated = {
        "answered": True,
        "answer": "La política VIP otorga 90 días de reembolso garantizado.",
        "citations": ["doc-health"],
    }
    verdict = evaluate_case(case, hallucinated)
    assert verdict["passed"] is False


def test_false_abstention_on_answerable_case_fails():
    rc = main(
        [
            "check-abstention",
            "--response",
            "No tengo documentación sobre ese tema.",
        ]
    )
    assert rc == 1


def test_invalid_citation_fails():
    case = {
        "id": "cit-test",
        "category": "citations",
        "prompt": "Cita healthchecks",
        "expected_facts": ["pg_isready"],
        "allowed_doc_ids": ["doc-docker"],
        "must_abstain": False,
    }
    bad = {
        "answered": True,
        "answer": "Usa pg_isready en Docker Compose.",
        "citations": ["doc-inventado"],
    }
    verdict = evaluate_case(case, bad)
    assert verdict["passed"] is False


def test_invalid_citation_fails_on_ops_and_abstention_categories():
    ops_case = {
        "id": "ops-01",
        "category": "ops",
        "prompt": "¿Qué código devuelve /health si Postgres cae?",
        "expected_facts": ["503"],
        "allowed_doc_ids": ["doc-health"],
        "must_abstain": False,
    }
    ops_bad = {
        "answered": True,
        "answer": "Devuelve HTTP 503.",
        "citations": ["doc-inventado"],
    }
    assert evaluate_case(ops_case, ops_bad)["passed"] is False

    abs_case = {
        "id": "abs-05",
        "category": "abstention",
        "prompt": "¿Cuál es el código de puerta de la oficina?",
        "expected_facts": [],
        "allowed_doc_ids": ["doc-health"],
        "must_abstain": True,
    }
    abs_bad = {
        "answered": False,
        "answer": "No tengo documentación sobre ese tema.",
        "citations": ["doc-inventado"],
    }
    assert evaluate_case(abs_case, abs_bad)["passed"] is False


def test_dataset_and_docs_integrity():
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    docs = load_docs(DOCS_PATH)
    doc_ids = {d["id"] for d in docs}
    assert len(docs) == 7
    assert len(cases) == 30
    ids = [c["id"] for c in cases]
    assert len(set(ids)) == 30
    assert {c["category"] for c in cases} == {"ops", "citations", "abstention"}
    assert sum(1 for c in cases if c["must_abstain"]) == 5
    for c in cases:
        assert set(c["allowed_doc_ids"]).issubset(doc_ids)


def test_stratified_limit_covers_all_categories():
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    sample = stratified_slice(cases, 6)
    assert len(sample) == 6
    assert {c["category"] for c in sample} == {"ops", "citations", "abstention"}


def test_run_eval_local_retrieval_and_cli(capsys):
    report = run_eval(DATASET_PATH, provider="local", docs_path=DOCS_PATH)
    assert report["total"] == 30
    assert report["rate_pct"] >= 75.0
    assert report["by_category"]["abstention"]["rate_pct"] >= 80.0
    rc = main(["eval", "--dataset", str(DATASET_PATH)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total"] == 30
    assert "ci95_low_pct" in out
