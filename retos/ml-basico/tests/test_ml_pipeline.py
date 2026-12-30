import json
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from app.ml_lab import (
    _summarize_slice,
    compare_ml_vs_llm_routing,
    demonstrate_data_leakage,
    expected_business_cost,
    generate_ticket_dataset,
    select_cost_optimal_threshold,
    temporal_split_indices,
    train_and_evaluate,
)


def test_four_way_temporal_split_covers_all_rows_without_overlap():
    ds = generate_ticket_dataset(n_samples=3000, seed=42)
    train_idx, cal_idx, th_val_idx, test_idx = temporal_split_indices(ds.days)

    assert len(train_idx) + len(cal_idx) + len(th_val_idx) + len(test_idx) == 3000
    assert ds.days[train_idx].max() < ds.days[cal_idx].min()
    assert ds.days[cal_idx].max() < ds.days[th_val_idx].min()
    assert ds.days[th_val_idx].max() < ds.days[test_idx].min()

    sets = [set(ds.ticket_ids[i]) for i in (train_idx, cal_idx, th_val_idx, test_idx)]
    assert sum(len(s) for s in sets) == len(set().union(*sets))


def test_exact_threshold_optimizer_handles_inverted_costs_beyond_0_85():
    y_val = np.array([0, 0, 0, 0, 1])
    probs = np.array([0.10, 0.20, 0.88, 0.90, 0.95])
    # Con FP muy caro ($120) vs FN barato ($12), el umbral óptimo debe quedar por encima de 0.90
    best_th, best_cost = select_cost_optimal_threshold(y_val, probs, cost_fn=12.0, cost_fp=120.0)
    assert best_th > 0.90
    assert best_cost == 0.0
    assert best_cost <= expected_business_cost(y_val, probs, 0.85, cost_fn=12.0, cost_fp=120.0)


def test_train_eval_separates_calibration_threshold_and_audits_intersections():
    res = train_and_evaluate(seed=42, cost_fn=120.0, cost_fp=12.0)
    ap = res["models_test_average_precision"]
    assert ap["logistic_regression"] > ap["dummy_prior"] + 0.25
    assert ap["hist_gradient_boosting"] > ap["dummy_prior"] + 0.25

    th = res["threshold_optimization"]
    assert th["val_cost_at_selected_usd"] <= th["val_cost_at_0_50_usd"]
    assert res["calibration"]["local_cpu_infer_ms_per_1k"] > 0

    slices = res["slice_audit"]
    for key in (
        "segment=enterprise",
        "segment=smb",
        "segment=startup",
        "channel=api",
        "channel=web",
        "channel=email",
        "startupxemail",
    ):
        assert key in slices
        assert "cost_usd" in slices[key] and "fn" in slices[key] and "fp" in slices[key]


def test_slice_summary_returns_none_when_no_positives():
    summary = _summarize_slice(
        y_s=np.array([0, 0, 0]),
        p_s=np.array([0.1, 0.2, 0.3]),
        pred_s=np.array([0, 0, 0]),
        cost_fn=120.0,
        cost_fp=12.0,
    )
    assert summary["average_precision"] is None
    assert summary["recall"] is None
    assert summary["precision"] is None
    assert summary["small_sample_warning"] is True


def test_leakage_demo_proves_future_feature_artificially_inflates_score():
    leak = demonstrate_data_leakage(seed=42)
    assert leak["leaked_test_ap"] > 0.95
    assert leak["artificial_inflation"] > 0.25


def test_hybrid_ml_plus_llm_routing_matches_tariff_formula_and_includes_threshold():
    cmp = compare_ml_vs_llm_routing(
        volume_per_month=1_000_000,
        llm_cost_per_1k_usd=0.60,
        ml_cost_per_1k_usd=0.002,
        seed=42,
    )
    low, high = cmp["ambiguous_band"]
    assert low <= cmp["operational_threshold"] <= high
    expected_hybrid = round(2.0 + 600.0 * (cmp["routed_to_llm_pct"] / 100.0), 2)
    assert abs(cmp["hybrid_ml_plus_llm_monthly_usd"] - expected_hybrid) <= 0.1
    assert cmp["local_cpu_infer_ms_per_1k"] > 0


def test_cli_subcommands_return_valid_json():
    script = ROOT_DIR / "app" / "ml_lab.py"
    for cmd in [["train-eval"], ["leakage-demo"], ["ml-vs-llm", "--volume", "500000"]]:
        proc = subprocess.run(
            [sys.executable, str(script), *cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        assert isinstance(json.loads(proc.stdout), dict)
