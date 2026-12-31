import argparse
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
import sys
from typing import Any

import duckdb
import polars as pl

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.contracts import validate_and_clean_orders
from app.generate_data import generate_datasets


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _chi2_df1_pvalue(chi2_stat: float) -> float:
    """Para df=1, chi2 = Z^2, así que P(Chi2 >= stat) = erfc(sqrt(stat / 2))."""
    if chi2_stat <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(chi2_stat / 2.0))


def check_fanout_duckdb(orders_clean: Path, order_items: Path) -> dict[str, Any]:
    """Compara LEFT JOIN ingenuo (fan-out) frente a LEFT JOIN con CTE pre-agregado en DuckDB."""
    con = duckdb.connect(":memory:")
    try:
        base_revenue, order_count = con.execute(
            "SELECT ROUND(SUM(amount_usd), 2), COUNT(*) FROM read_parquet(?)",
            [str(orders_clean)],
        ).fetchone()

        # Ambas consultas usan LEFT JOIN para aislar el efecto puro de multiplicación por fan-out
        naive_revenue, naive_rows = con.execute(
            """
            SELECT ROUND(SUM(o.amount_usd), 2), COUNT(*)
            FROM read_parquet(?) o
            LEFT JOIN read_parquet(?) i ON o.order_id = i.order_id
            """,
            [str(orders_clean), str(order_items)],
        ).fetchone()

        safe_revenue, safe_rows, total_units = con.execute(
            """
            WITH items_by_order AS (
                SELECT order_id, COUNT(*) AS item_lines, SUM(qty) AS total_qty
                FROM read_parquet(?)
                GROUP BY order_id
            )
            SELECT
                ROUND(SUM(o.amount_usd), 2),
                COUNT(*),
                SUM(COALESCE(i.total_qty, 0))
            FROM read_parquet(?) o
            LEFT JOIN items_by_order i ON o.order_id = i.order_id
            """,
            [str(order_items), str(orders_clean)],
        ).fetchone()
    finally:
        con.close()

    inflation_pct = round(((naive_revenue - base_revenue) / max(base_revenue, 1.0)) * 100, 1)
    return {
        "order_count": int(order_count),
        "expected_revenue_usd": float(base_revenue),
        "naive_join_rows": int(naive_rows),
        "naive_join_revenue_usd": float(naive_revenue),
        "fanout_inflation_pct": inflation_pct,
        "grain_safe_rows": int(safe_rows),
        "grain_safe_revenue_usd": float(safe_revenue),
        "total_units_sold": int(total_units),
        "grain_preserved": abs(float(safe_revenue) - float(base_revenue)) < 0.01
        and int(safe_rows) == int(order_count),
    }


def _winner_from_counts(conv_a: int, n_a: int, conv_b: int, n_b: int) -> str:
    # Compara proporciones exactas (conv_a * n_b vs conv_b * n_a) sin errores de redondeo
    lhs = conv_a * n_b
    rhs = conv_b * n_a
    if lhs > rhs:
        return "A"
    if rhs > lhs:
        return "B"
    return "TIE"


def analyze_simpson_cohorts(simpson_parquet: Path) -> dict[str, Any]:
    """Demuestra la paradoja de Simpson comparando proporciones exactas sin adjudicar empates."""
    con = duckdb.connect(":memory:")
    try:
        agg_rows = con.execute(
            """
            SELECT variant, COUNT(*) AS n, SUM(converted) AS conv
            FROM read_parquet(?)
            GROUP BY variant
            ORDER BY variant
            """,
            [str(simpson_parquet)],
        ).fetchall()

        seg_rows = con.execute(
            """
            SELECT device, variant, COUNT(*) AS n, SUM(converted) AS conv
            FROM read_parquet(?)
            GROUP BY device, variant
            ORDER BY device, variant
            """,
            [str(simpson_parquet)],
        ).fetchall()
    finally:
        con.close()

    aggregate = {
        v: {
            "n": int(n),
            "conversions": int(c),
            "rate_pct": round(100.0 * int(c) / int(n), 2),
        }
        for v, n, c in agg_rows
    }
    by_device: dict[str, dict[str, dict[str, Any]]] = {}
    for dev, v, n, c in seg_rows:
        by_device.setdefault(dev, {})[v] = {
            "n": int(n),
            "conversions": int(c),
            "rate_pct": round(100.0 * int(c) / int(n), 2),
        }

    agg_winner = _winner_from_counts(
        aggregate["A"]["conversions"],
        aggregate["A"]["n"],
        aggregate["B"]["conversions"],
        aggregate["B"]["n"],
    )
    segment_winners = {
        dev: _winner_from_counts(
            vals["A"]["conversions"],
            vals["A"]["n"],
            vals["B"]["conversions"],
            vals["B"]["n"],
        )
        for dev, vals in by_device.items()
    }
    paradox_detected = (
        agg_winner in {"A", "B"}
        and len(segment_winners) > 0
        and all(w in {"A", "B"} and w != agg_winner for w in segment_winners.values())
    )

    return {
        "aggregate": aggregate,
        "aggregate_winner": agg_winner,
        "by_device": by_device,
        "segment_winners": segment_winners,
        "simpson_paradox_detected": paradox_detected,
    }


def required_sample_size_per_variant(
    baseline_rate: float, mde_pp: float, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Calcula n por variante usando NormalDist().inv_cdf para cualquier alpha y potencia válidos."""
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate debe estar entre 0 y 1.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha debe estar entre 0 y 1.")
    if not (0.0 < power < 1.0):
        raise ValueError("power debe estar entre 0 y 1.")
    delta = mde_pp / 100.0
    if delta <= 0.0 or baseline_rate + delta >= 1.0:
        raise ValueError("mde_pp debe producir una proporción válida entre 0 y 1.")

    norm = NormalDist()
    z_alpha = norm.inv_cdf(1.0 - alpha / 2.0)
    z_beta = norm.inv_cdf(power)
    p1 = baseline_rate
    p2 = baseline_rate + delta
    p_bar = 0.5 * (p1 + p2)
    num = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    return math.ceil(num / (delta ** 2))


def analyze_ab_experiment(
    ab_parquet: Path,
    expected_split: float = 0.5,
    srm_alpha: float | None = None,
    planned_n_per_variant: int = 4438,
) -> dict[str, Any]:
    """Valida integridad del experimento, revisa SRM (retornando antes del z-test) y evalúa lift."""
    if srm_alpha is None:
        srm_alpha = float(os.getenv("MIN_SRM_PVALUE", "0.001"))
    if planned_n_per_variant <= 0:
        raise ValueError("planned_n_per_variant debe ser un entero mayor a 0.")

    df = pl.read_parquet(ab_parquet)
    required = {"experiment_id", "user_id", "variant", "converted"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Faltan columnas obligatorias en el dataset A/B: {missing}")

    if df.null_count().select(pl.sum_horizontal(pl.all())).item() > 0:
        raise ValueError("El dataset A/B contiene valores nulos en columnas críticas.")

    exp_ids = df["experiment_id"].unique().to_list()
    if len(exp_ids) != 1:
        raise ValueError(f"Se esperaba un único experiment_id, encontrados: {exp_ids}")

    if df["user_id"].n_unique() != df.height:
        raise ValueError("Existen user_id duplicados; deduce o corrige la unidad de aleatorización antes del z-test.")

    variants = set(df["variant"].unique().to_list())
    if variants != {"control", "treatment"}:
        raise ValueError(f"Las variantes deben ser exactamente control y treatment, recibidas: {sorted(variants)}")

    converted_vals = set(df["converted"].unique().to_list())
    if not converted_vals.issubset({0, 1}):
        raise ValueError(f"La columna 'converted' debe ser binaria {{0, 1}}, valores: {sorted(converted_vals)}")

    agg = (
        df.group_by("variant")
        .agg(
            pl.len().alias("n"),
            pl.col("converted").sum().alias("conv"),
        )
        .to_dicts()
    )
    by_variant = {row["variant"]: (int(row["n"]), int(row["conv"])) for row in agg}
    n_c, c_c = by_variant["control"]
    n_t, c_t = by_variant["treatment"]
    total = n_c + n_t

    # 1. Sample Ratio Mismatch (Chi-cuadrado, df=1) — si falla, retorna ANTES del z-test
    exp_c = total * expected_split
    exp_t = total * (1.0 - expected_split)
    chi2_srm = ((n_c - exp_c) ** 2) / exp_c + ((n_t - exp_t) ** 2) / exp_t
    srm_pvalue = _chi2_df1_pvalue(chi2_srm)
    srm_detected = srm_pvalue < srm_alpha

    base_payload: dict[str, Any] = {
        "experiment_id": exp_ids[0],
        "control": {"n": n_c, "conversions": c_c, "rate_pct": round((c_c / n_c) * 100, 2)},
        "treatment": {"n": n_t, "conversions": c_t, "rate_pct": round((c_t / n_t) * 100, 2)},
        "srm_chi2": round(chi2_srm, 3),
        "srm_pvalue": srm_pvalue,
        "srm_pvalue_sci": f"{srm_pvalue:.3e}",
        "srm_detected": srm_detected,
    }

    if srm_detected:
        return {
            **base_payload,
            "verdict": "INVALID_SRM",
            "note": "No se calcula lift ni p-value porque el experimento presenta Sample Ratio Mismatch.",
        }

    # 2. Comprobación de tamaño de muestra planificado y condiciones de aproximación normal
    normal_ok = min(c_c, n_c - c_c, c_t, n_t - c_t) >= 10
    if n_c < planned_n_per_variant or n_t < planned_n_per_variant or not normal_ok:
        return {
            **base_payload,
            "planned_n_per_variant": planned_n_per_variant,
            "verdict": "INSUFFICIENT_SAMPLE",
            "note": "No alcanza la muestra planificada o los conteos mínimos (>=10 éxitos/fracasos por brazo) para la aproximación normal.",
        }

    # 3. Dos proporciones (z-test bilateral e intervalo de confianza al 95%)
    p_c = c_c / n_c
    p_t = c_t / n_t
    diff = p_t - p_c
    pooled = (c_c + c_t) / total
    se_pooled = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_c + 1.0 / n_t))
    z_stat = diff / se_pooled if se_pooled > 0 else 0.0
    p_value = 2.0 * (1.0 - _norm_cdf(abs(z_stat)))

    se_unpooled = math.sqrt(p_c * (1.0 - p_c) / n_c + p_t * (1.0 - p_t) / n_t)
    z95 = NormalDist().inv_cdf(0.975)
    ci_low = diff - z95 * se_unpooled
    ci_high = diff + z95 * se_unpooled

    if p_value < 0.05 and diff > 0:
        verdict = "STATISTICALLY_SIGNIFICANT_GAIN"
    elif p_value < 0.05 and diff < 0:
        verdict = "STATISTICALLY_SIGNIFICANT_LOSS"
    else:
        verdict = "NO_SIGNIFICANT_DIFFERENCE"

    return {
        **base_payload,
        "planned_n_per_variant": planned_n_per_variant,
        "lift_pp": round(diff * 100, 2),
        "ci95_lift_pp": [round(ci_low * 100, 2), round(ci_high * 100, 2)],
        "z_stat": round(z_stat, 3),
        "p_value": round(p_value, 6),
        "verdict": verdict,
        "note": "Evalúa el límite inferior del IC 95% frente al costo operativo antes de decidir el lanzamiento comercial.",
    }


def main() -> int:
    default_dir = Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data")))
    default_seed = int(os.getenv("DATA_SEED", "42"))

    parser = argparse.ArgumentParser(description="Laboratorio local de Data Pipelines y Experimentos")
    parser.add_argument("--data-dir", type=Path, default=default_dir)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--seed", type=int, default=default_seed)

    sub.add_parser("validate")
    sub.add_parser("fanout-check")
    sub.add_parser("eda-cohorts")

    p_ab = sub.add_parser("ab-test")
    p_ab.add_argument("--file", required=True, help="Ruta a archivo Parquet de experimento A/B")
    p_ab.add_argument("--planned-n", type=int, default=4438)

    p_ss = sub.add_parser("sample-size")
    p_ss.add_argument("--baseline", type=float, required=True)
    p_ss.add_argument("--mde-pp", type=float, required=True)
    p_ss.add_argument("--alpha", type=float, default=0.05)
    p_ss.add_argument("--power", type=float, default=0.80)

    args = parser.parse_args()
    raw_dir = args.data_dir / "raw"
    clean_dir = args.data_dir / "clean"

    if args.cmd == "generate":
        res = generate_datasets(raw_dir, seed=args.seed)
    elif args.cmd == "validate":
        res = validate_and_clean_orders(
            raw_dir / "orders.parquet", clean_dir / "orders_clean.parquet"
        )
    elif args.cmd == "fanout-check":
        res = check_fanout_duckdb(
            clean_dir / "orders_clean.parquet", raw_dir / "order_items.parquet"
        )
    elif args.cmd == "eda-cohorts":
        res = analyze_simpson_cohorts(raw_dir / "simpson_cohorts.parquet")
    elif args.cmd == "ab-test":
        res = analyze_ab_experiment(Path(args.file), planned_n_per_variant=args.planned_n)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 2 if res["srm_detected"] else 0
    elif args.cmd == "sample-size":
        n = required_sample_size_per_variant(
            args.baseline, args.mde_pp, alpha=args.alpha, power=args.power
        )
        res = {
            "baseline_rate": args.baseline,
            "mde_pp": args.mde_pp,
            "alpha": args.alpha,
            "power": args.power,
            "sample_size_per_variant": n,
            "total_sample_size": n * 2,
        }
    else:
        return 1

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
