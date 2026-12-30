import json
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import polars as pl
import pytest

from app.analytics_lab import (
    analyze_ab_experiment,
    analyze_simpson_cohorts,
    check_fanout_duckdb,
    required_sample_size_per_variant,
)
from app.contracts import validate_and_clean_orders
from app.generate_data import generate_datasets


@pytest.fixture()
def workspace_data(tmp_path: Path) -> tuple[Path, Path]:
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    generate_datasets(raw_dir, seed=42)
    return raw_dir, clean_dir


def test_data_contract_preserves_accounting_and_quarantines_null_segment_and_nan(workspace_data):
    raw_dir, clean_dir = workspace_data
    report = validate_and_clean_orders(
        raw_dir / "orders.parquet", clean_dir / "orders_clean.parquet"
    )
    assert report["total_raw"] == 507
    assert report["duplicates_removed"] == 2
    assert report["quarantined_rows"] == 5
    assert report["clean_rows"] == 500
    assert (
        report["clean_rows"] + report["quarantined_rows"] + report["duplicates_removed"]
        == report["total_raw"]
    )
    assert set(report["quarantined_order_ids"]) == {
        "ORD-BAD-NEG",
        "ORD-BAD-NULL-USER",
        "ORD-BAD-NULL-SEG",
        "ORD-BAD-SEG",
        "ORD-BAD-NAN",
    }
    assert report["mean_amount_usd"] > report["median_amount_usd"]


def test_data_contract_handles_all_rejected_inf_and_missing_column(tmp_path: Path):
    bad_cols = tmp_path / "bad_cols.parquet"
    pl.DataFrame({"order_id": ["ORD-1"], "amount_usd": [10.0]}).write_parquet(bad_cols)
    with pytest.raises(ValueError, match="Faltan columnas obligatorias"):
        validate_and_clean_orders(bad_cols, tmp_path / "clean1.parquet")

    all_bad = tmp_path / "all_bad.parquet"
    pl.DataFrame(
        {
            "order_id": ["ORD-INF", "ORD-NSEG"],
            "user_id": ["U1", "U2"],
            "segment": ["smb", None],
            "amount_usd": [float("inf"), 50.0],
            "created_at": ["2026-01-01", "2026-01-02"],
        }
    ).write_parquet(all_bad)
    rep = validate_and_clean_orders(all_bad, tmp_path / "clean2.parquet")
    assert rep["clean_rows"] == 0
    assert rep["quarantined_rows"] == 2
    assert rep["median_amount_usd"] is None
    assert rep["mean_amount_usd"] is None


def test_duckdb_fanout_check_uses_left_join_and_keeps_zero_item_order(workspace_data):
    raw_dir, clean_dir = workspace_data
    rep = validate_and_clean_orders(
        raw_dir / "orders.parquet", clean_dir / "orders_clean.parquet"
    )
    res = check_fanout_duckdb(
        clean_dir / "orders_clean.parquet", raw_dir / "order_items.parquet"
    )
    assert res["order_count"] == 500
    assert res["expected_revenue_usd"] == rep["clean_revenue_usd"]
    assert res["naive_join_revenue_usd"] > res["expected_revenue_usd"]
    assert res["grain_preserved"] is True
    assert res["grain_safe_rows"] == 500
    assert res["grain_safe_revenue_usd"] == res["expected_revenue_usd"]
    assert res["total_units_sold"] > 0


def test_simpson_paradox_detects_inversion_and_handles_ties(workspace_data, tmp_path: Path):
    raw_dir, _ = workspace_data
    res = analyze_simpson_cohorts(raw_dir / "simpson_cohorts.parquet")
    assert res["aggregate_winner"] == "A"
    assert res["segment_winners"] == {"desktop": "B", "mobile": "B"}
    assert res["simpson_paradox_detected"] is True

    # Empates en ambos segmentos jamás deben disparar paradoja de Simpson
    tie_path = tmp_path / "tie.parquet"
    tie_rows = [
        {"session_id": f"S-{i}", "device": dev, "variant": var, "converted": 1 if i % 2 == 0 else 0}
        for i, (dev, var) in enumerate(
            [("desktop", "A")] * 10 + [("desktop", "B")] * 10 + [("mobile", "A")] * 10 + [("mobile", "B")] * 10
        )
    ]
    pl.DataFrame(tie_rows).write_parquet(tie_path)
    tie_res = analyze_simpson_cohorts(tie_path)
    assert tie_res["aggregate_winner"] == "TIE"
    assert tie_res["segment_winners"] == {"desktop": "TIE", "mobile": "TIE"}
    assert tie_res["simpson_paradox_detected"] is False


def test_ab_test_validates_clean_srm_insufficient_loss_and_duplicate_users(workspace_data, tmp_path: Path):
    raw_dir, _ = workspace_data
    clean = analyze_ab_experiment(raw_dir / "ab_clean.parquet", planned_n_per_variant=4438)
    assert clean["srm_detected"] is False
    assert clean["verdict"] == "STATISTICALLY_SIGNIFICANT_GAIN"
    assert clean["lift_pp"] > 0
    assert clean["ci95_lift_pp"][0] > 0

    srm = analyze_ab_experiment(raw_dir / "ab_srm.parquet", planned_n_per_variant=4438)
    assert srm["srm_detected"] is True
    assert srm["verdict"] == "INVALID_SRM"
    assert "lift_pp" not in srm  # no se reporta lift ni p-value cuando hay SRM

    # 0/2 vs 2/2 debe devolver INSUFFICIENT_SAMPLE, jamás ganancia significativa
    tiny = tmp_path / "tiny.parquet"
    pl.DataFrame(
        {
            "experiment_id": ["e1"] * 4,
            "user_id": ["u1", "u2", "u3", "u4"],
            "variant": ["control", "control", "treatment", "treatment"],
            "converted": [0, 0, 1, 1],
        }
    ).write_parquet(tiny)
    tiny_res = analyze_ab_experiment(tiny, planned_n_per_variant=100)
    assert tiny_res["verdict"] == "INSUFFICIENT_SAMPLE"

    # Pérdida estadísticamente significativa
    loss = tmp_path / "loss.parquet"
    loss_rows = [
        {"experiment_id": "e_loss", "user_id": f"c{i}", "variant": "control", "converted": 1 if i < 200 else 0}
        for i in range(1000)
    ] + [
        {"experiment_id": "e_loss", "user_id": f"t{i}", "variant": "treatment", "converted": 1 if i < 120 else 0}
        for i in range(1000)
    ]
    pl.DataFrame(loss_rows).write_parquet(loss)
    loss_res = analyze_ab_experiment(loss, planned_n_per_variant=1000)
    assert loss_res["verdict"] == "STATISTICALLY_SIGNIFICANT_LOSS"

    # Usuarios duplicados deben ser rechazados con ValueError
    dups = tmp_path / "dups.parquet"
    pl.DataFrame(
        {
            "experiment_id": ["e_dup"] * 4,
            "user_id": ["u1", "u1", "u2", "u3"],
            "variant": ["control", "control", "treatment", "treatment"],
            "converted": [1, 1, 0, 1],
        }
    ).write_parquet(dups)
    with pytest.raises(ValueError, match="duplicados"):
        analyze_ab_experiment(dups, planned_n_per_variant=2)


def test_sample_size_calculator_supports_arbitrary_alpha_and_power():
    assert required_sample_size_per_variant(0.12, 2.0, alpha=0.05, power=0.80) == 4438
    assert required_sample_size_per_variant(0.12, 2.0, alpha=0.10, power=0.80) == 3496
    assert required_sample_size_per_variant(0.12, 2.0, alpha=0.01, power=0.80) == 6604
    with pytest.raises(ValueError):
        required_sample_size_per_variant(0.12, 2.0, alpha=1.2, power=0.80)


def test_cli_ab_test_exits_2_with_invalid_srm_verdict(tmp_path: Path):
    script = ROOT_DIR / "app" / "analytics_lab.py"
    gen = subprocess.run(
        [sys.executable, str(script), "--data-dir", str(tmp_path), "generate", "--seed", "42"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(gen.stdout)["orders_raw"] == 507

    srm_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--data-dir",
            str(tmp_path),
            "ab-test",
            "--file",
            str(tmp_path / "raw" / "ab_srm.parquet"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert srm_run.returncode == 2
    payload = json.loads(srm_run.stdout)
    assert payload["verdict"] == "INVALID_SRM"
    assert "lift_pp" not in payload
