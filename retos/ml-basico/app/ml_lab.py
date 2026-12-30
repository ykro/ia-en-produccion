import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SEGMENTS = ("enterprise", "smb", "startup")
CHANNELS = ("api", "web", "email")


@dataclass
class TicketDataset:
    days: np.ndarray
    num_features: np.ndarray  # [error_rate_5xx, retries_last_hour, affected_users_log, account_age_days]
    cat_features: np.ndarray  # [segment, channel]
    leaked_future_feature: np.ndarray  # minutos hasta la resolución (solo disponible después del cierre)
    y: np.ndarray
    ticket_ids: np.ndarray


def generate_ticket_dataset(n_samples: int = 3000, seed: int = 42) -> TicketDataset:
    """Genera tickets cronológicos (días 1..180) con ~12% de prevalencia global de incidentes P1."""
    rng = np.random.default_rng(seed)
    days = np.sort(rng.integers(1, 181, size=n_samples))
    ticket_ids = np.array([f"TKT-{i + 1:05d}" for i in range(n_samples)])

    segment_idx = rng.choice([0, 1, 2], size=n_samples, p=[0.25, 0.45, 0.30])
    channel_idx = rng.choice([0, 1, 2], size=n_samples, p=[0.35, 0.40, 0.25])
    seg_col = np.array([SEGMENTS[i] for i in segment_idx])
    ch_col = np.array([CHANNELS[i] for i in channel_idx])

    error_rate_5xx = rng.exponential(scale=1.2, size=n_samples)
    retries_last_hour = rng.poisson(lam=3.0, size=n_samples).astype(float)
    affected_users_log = rng.normal(loc=2.2, scale=1.1, size=n_samples).clip(0.0, 8.0)
    account_age_days = rng.integers(5, 900, size=n_samples).astype(float)

    seg_boost = np.where(segment_idx == 0, 1.0, np.where(segment_idx == 1, 0.0, -0.5))
    ch_boost = np.where(channel_idx == 0, 0.5, np.where(channel_idx == 2, -0.4, 0.0))
    burst_interaction = np.where((error_rate_5xx > 1.8) & (affected_users_log > 2.4), 2.4, 0.0)
    new_account_storm = np.where((account_age_days < 180) & (retries_last_hour >= 4), 1.7, 0.0)
    time_drift = np.where(days > 150, 0.2, 0.0)

    logit = (
        -5.8
        + 0.75 * error_rate_5xx
        + 0.16 * retries_last_hour
        + 0.35 * affected_users_log
        + burst_interaction
        + new_account_storm
        + seg_boost
        + ch_boost
        + time_drift
        + rng.normal(0.0, 0.65, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n_samples) < prob).astype(int)

    # Feature con data leakage del futuro: los incidentes P1 tardan más en resolverse
    leaked_future_feature = np.where(
        y == 1,
        rng.normal(240.0, 35.0, size=n_samples),
        rng.normal(35.0, 15.0, size=n_samples),
    ).clip(5.0, 600.0)

    num_features = np.column_stack(
        [error_rate_5xx, retries_last_hour, affected_users_log, account_age_days]
    )
    cat_features = np.column_stack([seg_col, ch_col])
    return TicketDataset(
        days=days,
        num_features=num_features,
        cat_features=cat_features,
        leaked_future_feature=leaked_future_feature,
        y=y,
        ticket_ids=ticket_ids,
    )


def temporal_split_indices(
    days: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split cronológico en 4 bloques sin reutilizar validación: train<=120, cal 121..135, th_val 136..150, test 151..180."""
    train_idx = np.where(days <= 120)[0]
    cal_idx = np.where((days > 120) & (days <= 135))[0]
    th_val_idx = np.where((days > 135) & (days <= 150))[0]
    test_idx = np.where(days > 150)[0]
    return train_idx, cal_idx, th_val_idx, test_idx


def _stack_features(ds: TicketDataset, idx: np.ndarray, include_leak: bool = False) -> np.ndarray:
    num = ds.num_features[idx]
    if include_leak:
        num = np.column_stack([num, ds.leaked_future_feature[idx]])
    return np.hstack([num.astype(object), ds.cat_features[idx].astype(object)])


def _build_preprocessor(num_count: int) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(range(num_count))),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [num_count, num_count + 1],
            ),
        ]
    )


def expected_business_cost(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    cost_fn: float = 120.0,
    cost_fp: float = 12.0,
) -> float:
    preds = (probs >= threshold).astype(int)
    fn = int(np.sum((y_true == 1) & (preds == 0)))
    fp = int(np.sum((y_true == 0) & (preds == 1)))
    return float(fn * cost_fn + fp * cost_fp)


def select_cost_optimal_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    cost_fn: float = 120.0,
    cost_fp: float = 12.0,
) -> tuple[float, float]:
    """Evalúa todos los umbrales candidatos exactos sin redondear para hallar el mínimo exacto en validación."""
    if len(val_probs) == 0:
        raise ValueError("val_probs no puede estar vacío.")
    candidates = np.unique(
        np.r_[0.0, val_probs, np.nextafter(float(np.max(val_probs)), np.inf)]
    )
    best_th = float(candidates[0])
    best_cost = math.inf
    for th in candidates:
        cost = expected_business_cost(y_val, val_probs, float(th), cost_fn, cost_fp)
        if cost < best_cost:
            best_cost = cost
            best_th = float(th)
    return best_th, best_cost


def _summarize_slice(
    y_s: np.ndarray, p_s: np.ndarray, pred_s: np.ndarray, cost_fn: float, cost_fp: float
) -> dict[str, Any]:
    n = int(len(y_s))
    positives = int(np.sum(y_s == 1))
    predicted_pos = int(np.sum(pred_s == 1))
    fn = int(np.sum((y_s == 1) & (pred_s == 0)))
    fp = int(np.sum((y_s == 0) & (pred_s == 1)))
    return {
        "n": n,
        "positives": positives,
        "fn": fn,
        "fp": fp,
        "cost_usd": round(float(fn * cost_fn + fp * cost_fp), 2),
        "average_precision": round(float(average_precision_score(y_s, p_s)), 3)
        if positives > 0
        else None,
        "recall": round(float(recall_score(y_s, pred_s, zero_division=0)), 3)
        if positives > 0
        else None,
        "precision": round(float(precision_score(y_s, pred_s, zero_division=0)), 3)
        if predicted_pos > 0
        else None,
        "small_sample_warning": positives < 10,
    }


def train_and_evaluate(
    seed: int = 42, cost_fn: float = 120.0, cost_fp: float = 12.0
) -> dict[str, Any]:
    ds = generate_ticket_dataset(n_samples=3000, seed=seed)
    train_idx, cal_idx, th_val_idx, test_idx = temporal_split_indices(ds.days)

    X_train, y_train = _stack_features(ds, train_idx), ds.y[train_idx]
    X_cal, y_cal = _stack_features(ds, cal_idx), ds.y[cal_idx]
    X_th, y_th = _stack_features(ds, th_val_idx), ds.y[th_val_idx]
    X_test, y_test = _stack_features(ds, test_idx), ds.y[test_idx]

    # 1. Baseline Dummy
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    dummy_ap = float(average_precision_score(y_test, dummy.predict_proba(X_test)[:, 1]))

    # 2. Baseline lineal (LogisticRegression dentro de Pipeline sin leakage)
    lr_pipe = Pipeline(
        [
            ("prep", _build_preprocessor(4)),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_ap = float(average_precision_score(y_test, lr_pipe.predict_proba(X_test)[:, 1]))

    # 3. Gradient Boosting tabular (HistGradientBoostingClassifier)
    gb_pipe = Pipeline(
        [
            ("prep", _build_preprocessor(4)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=4,
                    learning_rate=0.06,
                    max_iter=150,
                    min_samples_leaf=25,
                    random_state=seed,
                ),
            ),
        ]
    )
    gb_pipe.fit(X_train, y_train)
    raw_test_probs = gb_pipe.predict_proba(X_test)[:, 1]
    raw_brier = float(brier_score_loss(y_test, raw_test_probs))

    # Calibración en días 121..135 (cal_idx) y selección de umbral en días 136..150 (th_val_idx)
    calibrator = CalibratedClassifierCV(FrozenEstimator(gb_pipe), method="sigmoid")
    calibrator.fit(X_cal, y_cal)

    th_val_probs = calibrator.predict_proba(X_th)[:, 1]
    t0 = time.perf_counter()
    test_probs = calibrator.predict_proba(X_test)[:, 1]
    infer_ms_per_1k = round(((time.perf_counter() - t0) * 1000.0) * (1000.0 / len(X_test)), 2)

    gb_ap = float(average_precision_score(y_test, test_probs))
    cal_brier = float(brier_score_loss(y_test, test_probs))

    best_th, val_opt_cost = select_cost_optimal_threshold(y_th, th_val_probs, cost_fn, cost_fp)
    val_cost_default = expected_business_cost(y_th, th_val_probs, 0.5, cost_fn, cost_fp)
    test_cost_default = expected_business_cost(y_test, test_probs, 0.5, cost_fn, cost_fp)
    test_cost_opt = expected_business_cost(y_test, test_probs, best_th, cost_fn, cost_fp)

    preds_opt = (test_probs >= best_th).astype(int)
    test_precision = float(precision_score(y_test, preds_opt, zero_division=0))
    test_recall = float(recall_score(y_test, preds_opt, zero_division=0))

    # 4. Análisis de errores por slice individual e intersección segment x channel
    slices: dict[str, dict[str, Any]] = {}
    test_segments = ds.cat_features[test_idx, 0]
    test_channels = ds.cat_features[test_idx, 1]
    for group_name, col_vals in [("segment", test_segments), ("channel", test_channels)]:
        for val in sorted(set(col_vals)):
            mask = col_vals == val
            slices[f"{group_name}={val}"] = _summarize_slice(
                y_test[mask], test_probs[mask], preds_opt[mask], cost_fn, cost_fp
            )

    for seg in sorted(set(test_segments)):
        for ch in sorted(set(test_channels)):
            mask = (test_segments == seg) & (test_channels == ch)
            if int(np.sum(mask)) > 0:
                slices[f"{seg}x{ch}"] = _summarize_slice(
                    y_test[mask], test_probs[mask], preds_opt[mask], cost_fn, cost_fp
                )

    return {
        "split": {
            "train_n": int(len(train_idx)),
            "cal_n": int(len(cal_idx)),
            "cal_positives": int(np.sum(y_cal == 1)),
            "threshold_val_n": int(len(th_val_idx)),
            "threshold_val_positives": int(np.sum(y_th == 1)),
            "test_n": int(len(test_idx)),
            "train_max_day": int(ds.days[train_idx].max()),
            "cal_day_range": [int(ds.days[cal_idx].min()), int(ds.days[cal_idx].max())],
            "threshold_val_day_range": [int(ds.days[th_val_idx].min()), int(ds.days[th_val_idx].max())],
            "test_min_day": int(ds.days[test_idx].min()),
            "global_positive_rate_pct": round(float(ds.y.mean() * 100), 2),
            "test_positive_rate_pct": round(float(y_test.mean() * 100), 2),
        },
        "models_test_average_precision": {
            "dummy_prior": round(dummy_ap, 4),
            "logistic_regression": round(lr_ap, 4),
            "hist_gradient_boosting": round(gb_ap, 4),
            "note": "Si LogisticRegression iguala o supera a Boosting sobre este split, compara costo operativo y simplicidad antes de complejizar.",
        },
        "calibration": {
            "raw_brier_test": round(raw_brier, 4),
            "calibrated_brier_test": round(cal_brier, 4),
            "local_cpu_infer_ms_per_1k": infer_ms_per_1k,
        },
        "threshold_optimization": {
            "cost_fn_usd": cost_fn,
            "cost_fp_usd": cost_fp,
            "selected_threshold_on_val": round(best_th, 6),
            "val_cost_at_0_50_usd": round(val_cost_default, 2),
            "val_cost_at_selected_usd": round(val_opt_cost, 2),
            "test_cost_at_0_50_usd": round(test_cost_default, 2),
            "test_cost_at_selected_usd": round(test_cost_opt, 2),
            "test_cost_delta_usd": round(test_cost_default - test_cost_opt, 2),
            "test_precision_at_selected": round(test_precision, 3),
            "test_recall_at_selected": round(test_recall, 3),
        },
        "slice_audit": slices,
    }


def demonstrate_data_leakage(seed: int = 42) -> dict[str, Any]:
    """Compara el mismo modelo con y sin una feature posterior al cierre (resolved_in_minutes)."""
    ds = generate_ticket_dataset(n_samples=3000, seed=seed)
    train_idx, _, _, test_idx = temporal_split_indices(ds.days)
    y_train, y_test = ds.y[train_idx], ds.y[test_idx]

    clean_pipe = Pipeline(
        [
            ("prep", _build_preprocessor(4)),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    clean_pipe.fit(_stack_features(ds, train_idx, include_leak=False), y_train)
    clean_ap = float(
        average_precision_score(
            y_test, clean_pipe.predict_proba(_stack_features(ds, test_idx, include_leak=False))[:, 1]
        )
    )

    leaked_pipe = Pipeline(
        [
            ("prep", _build_preprocessor(5)),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    leaked_pipe.fit(_stack_features(ds, train_idx, include_leak=True), y_train)
    leaked_ap = float(
        average_precision_score(
            y_test, leaked_pipe.predict_proba(_stack_features(ds, test_idx, include_leak=True))[:, 1]
        )
    )

    return {
        "clean_test_ap": round(clean_ap, 4),
        "leaked_test_ap": round(leaked_ap, 4),
        "artificial_inflation": round(leaked_ap - clean_ap, 4),
        "warning": "La feature del futuro infla Average Precision artificialmente y no existe al momento de predecir.",
    }


def compare_ml_vs_llm_routing(
    volume_per_month: int = 1_000_000,
    ambiguous_band: tuple[float, float] | None = None,
    llm_cost_per_1k_usd: float = 0.60,
    ml_cost_per_1k_usd: float = 0.002,
    cost_fn: float = 120.0,
    cost_fp: float = 12.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Estima gasto mensual (bajo supuestos de tarifa) y mide latencia local en CPU para routing híbrido."""
    ds = generate_ticket_dataset(n_samples=3000, seed=seed)
    train_idx, cal_idx, th_val_idx, test_idx = temporal_split_indices(ds.days)
    pipe = Pipeline(
        [
            ("prep", _build_preprocessor(4)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=4, learning_rate=0.06, max_iter=150, min_samples_leaf=25, random_state=seed
                ),
            ),
        ]
    )
    pipe.fit(_stack_features(ds, train_idx), ds.y[train_idx])
    cal = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")
    cal.fit(_stack_features(ds, cal_idx), ds.y[cal_idx])
    th_val_probs = cal.predict_proba(_stack_features(ds, th_val_idx))[:, 1]
    op_th, _ = select_cost_optimal_threshold(ds.y[th_val_idx], th_val_probs, cost_fn, cost_fp)

    X_test = _stack_features(ds, test_idx)
    t0 = time.perf_counter()
    probs = cal.predict_proba(X_test)[:, 1]
    cpu_ms_per_1k = round(((time.perf_counter() - t0) * 1000.0) * (1000.0 / len(X_test)), 2)

    # Banda ambigua centrada alrededor del umbral operativo (o personalizada)
    if ambiguous_band is None:
        low = round(min(op_th, max(0.02, op_th * 0.5)), 4)
        high = round(min(1.0, max(op_th, op_th * 3.0, op_th + 0.25)), 4)
    else:
        low, high = ambiguous_band

    routed_fraction = float(np.mean((probs >= low) & (probs <= high)))
    all_llm_usd = (volume_per_month / 1000.0) * llm_cost_per_1k_usd
    only_ml_usd = (volume_per_month / 1000.0) * ml_cost_per_1k_usd
    hybrid_usd = only_ml_usd + all_llm_usd * routed_fraction

    return {
        "assumptions": {
            "llm_cost_per_1k_usd": llm_cost_per_1k_usd,
            "ml_cost_per_1k_usd": ml_cost_per_1k_usd,
            "note": "Solo estima costo de inferencia; valida además calidad del LLM y usa escalamiento asíncrono si el SLA exige <20 ms.",
        },
        "volume_per_month": volume_per_month,
        "operational_threshold": round(op_th, 4),
        "ambiguous_band": [low, high],
        "routed_to_llm_pct": round(routed_fraction * 100, 2),
        "local_cpu_infer_ms_per_1k": cpu_ms_per_1k,
        "all_llm_monthly_usd": round(all_llm_usd, 2),
        "only_ml_monthly_usd": round(only_ml_usd, 2),
        "hybrid_ml_plus_llm_monthly_usd": round(hybrid_usd, 2),
        "savings_vs_all_llm_pct": round(((all_llm_usd - hybrid_usd) / max(all_llm_usd, 1e-9)) * 100, 1),
    }


def main() -> int:
    default_seed = int(os.getenv("ML_SEED", "42"))
    default_fn = float(os.getenv("COST_FALSE_NEGATIVE_USD", "120"))
    default_fp = float(os.getenv("COST_FALSE_POSITIVE_USD", "12"))

    parser = argparse.ArgumentParser(description="Laboratorio local de Machine Learning Básico")
    parser.add_argument("--seed", type=int, default=default_seed)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train-eval")
    p_train.add_argument("--cost-fn", type=float, default=default_fn)
    p_train.add_argument("--cost-fp", type=float, default=default_fp)

    sub.add_parser("leakage-demo")

    p_cmp = sub.add_parser("ml-vs-llm")
    p_cmp.add_argument("--volume", type=int, default=1_000_000)
    p_cmp.add_argument("--cost-fn", type=float, default=default_fn)
    p_cmp.add_argument("--cost-fp", type=float, default=default_fp)

    args = parser.parse_args()
    if args.cmd == "train-eval":
        res = train_and_evaluate(seed=args.seed, cost_fn=args.cost_fn, cost_fp=args.cost_fp)
    elif args.cmd == "leakage-demo":
        res = demonstrate_data_leakage(seed=args.seed)
    elif args.cmd == "ml-vs-llm":
        res = compare_ml_vs_llm_routing(
            volume_per_month=args.volume,
            cost_fn=args.cost_fn,
            cost_fp=args.cost_fp,
            seed=args.seed,
        )
    else:
        return 1

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
