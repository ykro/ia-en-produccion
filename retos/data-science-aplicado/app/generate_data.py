from pathlib import Path
import random

import polars as pl


def generate_datasets(raw_dir: Path, seed: int = 42) -> dict[str, int]:
    """Genera datasets reproducibles con duplicados, nulos, NaN, orden sin ítems y A/B tests."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. Tabla de órdenes (incluye una orden válida sin ítems en order_items para probar LEFT JOIN)
    orders_rows = []
    order_items_rows = []
    segments = ["enterprise", "smb", "startup"]

    for idx in range(1, 501):
        order_id = f"ORD-{idx:04d}"
        user_id = f"USR-{(idx % 120) + 1:04d}"
        segment = segments[idx % 3]
        item_count = 0 if idx == 500 else rng.randint(1, 4)
        base_amount = round(rng.uniform(25.0, 280.0), 2)
        if segment == "enterprise":
            base_amount = round(base_amount * 3.5, 2)
        if idx in (50, 250):
            base_amount = 18500.0
        created_at = f"2026-01-{(idx % 28) + 1:02d}T10:00:00Z"
        orders_rows.append(
            {
                "order_id": order_id,
                "user_id": user_id,
                "segment": segment,
                "amount_usd": float(base_amount),
                "created_at": created_at,
            }
        )
        for line in range(1, item_count + 1):
            order_items_rows.append(
                {
                    "item_id": f"{order_id}-L{line}",
                    "order_id": order_id,
                    "sku": f"SKU-{rng.randint(10, 40)}",
                    "qty": rng.randint(1, 3),
                }
            )

    # Casos de calidad inyectados para probar contratos y cuarentena sin pérdida silenciosa
    orders_rows.append(dict(orders_rows[0]))  # duplicado exacto
    orders_rows.append(dict(orders_rows[1]))  # duplicado exacto
    orders_rows.append(
        {
            "order_id": "ORD-BAD-NEG",
            "user_id": "USR-0001",
            "segment": "smb",
            "amount_usd": -45.0,
            "created_at": "2026-01-12T10:00:00Z",
        }
    )
    orders_rows.append(
        {
            "order_id": "ORD-BAD-NULL-USER",
            "user_id": None,
            "segment": "startup",
            "amount_usd": 99.0,
            "created_at": "2026-01-13T10:00:00Z",
        }
    )
    orders_rows.append(
        {
            "order_id": "ORD-BAD-NULL-SEG",
            "user_id": "USR-0007",
            "segment": None,
            "amount_usd": 140.0,
            "created_at": "2026-01-13T12:00:00Z",
        }
    )
    orders_rows.append(
        {
            "order_id": "ORD-BAD-SEG",
            "user_id": "USR-0005",
            "segment": "unknown_tier",
            "amount_usd": 120.0,
            "created_at": "2026-01-14T10:00:00Z",
        }
    )
    orders_rows.append(
        {
            "order_id": "ORD-BAD-NAN",
            "user_id": "USR-0009",
            "segment": "enterprise",
            "amount_usd": float("nan"),
            "created_at": "2026-01-15T10:00:00Z",
        }
    )

    orders_df = pl.DataFrame(orders_rows)
    items_df = pl.DataFrame(order_items_rows)
    orders_df.write_parquet(raw_dir / "orders.parquet")
    items_df.write_parquet(raw_dir / "order_items.parquet")

    # 2. A/B test limpio con muestra >= plan (4,500 por variante = 9,000 usuarios únicos)
    ab_clean_rows = []
    for uid in range(1, 9001):
        variant = "control" if uid % 2 == 0 else "treatment"
        rate = 0.12 if variant == "control" else 0.145
        converted = 1 if rng.random() < rate else 0
        ab_clean_rows.append(
            {
                "experiment_id": "exp_checkout_v2",
                "user_id": f"U-{uid:05d}",
                "variant": variant,
                "converted": converted,
            }
        )
    pl.DataFrame(ab_clean_rows).write_parquet(raw_dir / "ab_clean.parquet")

    # 3. A/B test con Sample Ratio Mismatch (58% control vs 42% treatment)
    ab_srm_rows = []
    for uid in range(1, 9001):
        variant = "control" if rng.random() < 0.58 else "treatment"
        rate = 0.12 if variant == "control" else 0.15
        converted = 1 if rng.random() < rate else 0
        ab_srm_rows.append(
            {
                "experiment_id": "exp_broken_srm",
                "user_id": f"U-{uid:05d}",
                "variant": variant,
                "converted": converted,
            }
        )
    pl.DataFrame(ab_srm_rows).write_parquet(raw_dir / "ab_srm.parquet")

    # 4. Dataset con paradoja de Simpson por cohorte (mobile vs desktop)
    simpson_rows = []
    cohorts = [
        ("desktop", "A", 800, 320),  # 40.0%
        ("desktop", "B", 200, 90),   # 45.0%
        ("mobile", "A", 200, 20),    # 10.0%
        ("mobile", "B", 800, 120),   # 15.0%
    ]
    row_id = 1
    for seg, variant, total, convs in cohorts:
        for i in range(total):
            simpson_rows.append(
                {
                    "session_id": f"SES-{row_id:05d}",
                    "device": seg,
                    "variant": variant,
                    "converted": 1 if i < convs else 0,
                }
            )
            row_id += 1
    pl.DataFrame(simpson_rows).write_parquet(raw_dir / "simpson_cohorts.parquet")

    return {
        "orders_raw": orders_df.height,
        "order_items_raw": items_df.height,
        "ab_clean": len(ab_clean_rows),
        "ab_srm": len(ab_srm_rows),
        "simpson_cohorts": len(simpson_rows),
    }
