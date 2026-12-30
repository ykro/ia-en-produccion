from pathlib import Path
from typing import Any

import polars as pl

REQUIRED_ORDER_COLUMNS = {"order_id", "user_id", "segment", "amount_usd", "created_at"}
VALID_SEGMENTS = ["enterprise", "smb", "startup"]


def validate_and_clean_orders(
    raw_parquet: Path, clean_parquet: Path
) -> dict[str, Any]:
    """Valida esquema, tipos, duplicados y cuarentena sin perder filas por máscaras nulas ni NaN."""
    df = pl.read_parquet(raw_parquet)
    missing_cols = sorted(REQUIRED_ORDER_COLUMNS - set(df.columns))
    if missing_cols:
        raise ValueError(f"Faltan columnas obligatorias en orders: {missing_cols}")

    # Verifica tipos compatibles en columnas clave
    schema = df.schema
    if not schema["amount_usd"].is_numeric():
        raise ValueError(f"La columna 'amount_usd' debe ser numérica, recibido: {schema['amount_usd']}")
    for str_col in ("order_id", "user_id", "segment", "created_at"):
        dtype = schema[str_col]
        if dtype not in (pl.String, pl.Utf8, pl.Null):
            raise ValueError(f"La columna '{str_col}' debe ser texto, recibido: {dtype}")

    total_raw = df.height

    # 1. Evalúa validez por fila ANTES de deduplicar para preferir registros válidos ante duplicados contradictorios
    valid_expr = (
        pl.col("order_id").is_not_null()
        & pl.col("user_id").is_not_null()
        & pl.col("created_at").is_not_null()
        & pl.col("segment").is_not_null()
        & pl.col("segment").is_in(VALID_SEGMENTS)
        & pl.col("amount_usd").is_not_null()
        & pl.col("amount_usd").cast(pl.Float64).is_finite()
        & (pl.col("amount_usd").cast(pl.Float64) > 0)
    ).fill_null(False)

    annotated = df.with_columns(valid_expr.alias("_is_valid"))

    # 2. Deduplica por order_id manteniendo primero filas válidas; filas con order_id nulo pasan directo a cuarentena
    non_null_id = annotated.filter(pl.col("order_id").is_not_null()).sort(
        ["_is_valid"], descending=True, maintain_order=True
    )
    deduped_non_null = non_null_id.unique(subset=["order_id"], keep="first", maintain_order=True)
    duplicates_removed = non_null_id.height - deduped_non_null.height

    null_id_rows = annotated.filter(pl.col("order_id").is_null())
    combined = pl.concat([deduped_non_null, null_id_rows], how="vertical")

    clean_df = combined.filter(pl.col("_is_valid")).drop("_is_valid")
    quarantined_df = combined.filter(~pl.col("_is_valid")).drop("_is_valid")

    # Invariante contable obligatorio: ninguna fila se pierde en silencio
    if clean_df.height + quarantined_df.height + duplicates_removed != total_raw:
        raise RuntimeError("Inconsistencia contable en el contrato de datos.")

    clean_parquet.parent.mkdir(parents=True, exist_ok=True)
    clean_df.write_parquet(clean_parquet)
    quarantined_df.write_parquet(clean_parquet.parent / "orders_quarantine.parquet")

    if clean_df.height > 0:
        revenue = round(float(clean_df["amount_usd"].sum()), 2)
        median_amt: float | None = round(float(clean_df["amount_usd"].median()), 2)
        mean_amt: float | None = round(float(clean_df["amount_usd"].mean()), 2)
    else:
        revenue = 0.0
        median_amt = None
        mean_amt = None

    return {
        "total_raw": total_raw,
        "duplicates_removed": duplicates_removed,
        "quarantined_rows": quarantined_df.height,
        "quarantined_order_ids": quarantined_df["order_id"].to_list(),
        "clean_rows": clean_df.height,
        "clean_revenue_usd": revenue,
        "median_amount_usd": median_amt,
        "mean_amount_usd": mean_amt,
    }
