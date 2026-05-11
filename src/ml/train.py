"""Train a RandomForest classifier on (worker, shift) outcomes.

Reads parquet inputs from ``data/``, builds leakage-free features per
historical (shift, worker) row, trains a RandomForest, evaluates on a
20% stratified hold-out, and writes the model + metadata next to this file.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

# Make local imports work no matter where this script is launched from.
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.features import (  # noqa: E402
    FEATURE_COLUMNS,
    detect_personal_mention,
    haversine_km,
)

MODEL_VERSION = "v1.0.0"
DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = HERE / "model.pkl"
FEATURE_COLUMNS_PATH = HERE / "feature_columns.json"
METRICS_PATH = HERE / "metrics.json"


def _log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def load_data() -> dict[str, pd.DataFrame]:
    _log("loading parquet inputs")
    return {
        "workers": pd.read_parquet(DATA_DIR / "workers.parquet"),
        "stores": pd.read_parquet(DATA_DIR / "stores.parquet"),
        "professions": pd.read_parquet(DATA_DIR / "professions.parquet"),
        "shifts_history": pd.read_parquet(DATA_DIR / "shifts_history.parquet"),
        "shift_outcomes": pd.read_parquet(DATA_DIR / "shift_outcomes.parquet"),
    }


def build_dataset(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join inputs and compute all features per (shift, worker) row."""
    shifts = tables["shifts_history"]
    outcomes = tables["shift_outcomes"]
    workers = tables["workers"]
    stores = tables["stores"]

    _log(f"shifts={len(shifts)}, outcomes={len(outcomes)}, workers={len(workers)}")

    df = outcomes.merge(shifts, on="shift_id", how="inner", validate="one_to_one")
    df = df.merge(
        workers.rename(
            columns={
                "current_lat": "worker_lat",
                "current_lon": "worker_lon",
                "full_name": "worker_full_name",
                "phone": "worker_phone",
                "registration_date": "worker_registration_date",
            }
        ),
        on="worker_id",
        how="left",
    )
    df = df.merge(
        stores.rename(columns={"lat": "store_lat", "lon": "store_lon", "name": "store_name", "type": "store_type"}),
        on="store_id",
        how="left",
    )

    df = df.sort_values("planned_start", kind="mergesort").reset_index(drop=True)

    # --- Leakage-free historical counts -------------------------------------
    # Only past *attended* shifts of the same worker count toward their history.
    attended = df["attended"].astype("int64")

    # shifts_total (worker)
    g_w = df.groupby("worker_id", sort=False)
    df["shifts_total"] = g_w["attended"].cumsum() - attended  # exclude current row

    # shifts_in_store (worker, store)
    g_ws = df.groupby(["worker_id", "store_id"], sort=False)
    df["shifts_in_store"] = g_ws["attended"].cumsum() - attended

    # shifts_in_profession (worker, profession)
    g_wp = df.groupby(["worker_id", "profession_id"], sort=False)
    df["shifts_in_profession"] = g_wp["attended"].cumsum() - attended

    # shifts_in_store_profession (worker, store, profession)
    g_wsp = df.groupby(["worker_id", "store_id", "profession_id"], sort=False)
    df["shifts_in_store_profession"] = g_wsp["attended"].cumsum() - attended

    # is_favorite_in_store: store accounts for the largest share of worker history so far
    # Compute prior shifts in each (worker, all stores) using cumcount over attended only.
    # A worker's "favorite" store at time t is the store they've attended most up to t-1.
    # Approximation: favorite if shifts_in_store >= max over other stores.
    # We compute via groupby max on shifts_in_store within worker up to current order.
    df["_w_max_in_store"] = (
        df.groupby("worker_id", sort=False)["shifts_in_store"].transform("cummax")
    )
    df["is_favorite_in_store"] = (
        (df["shifts_in_store"] >= df["_w_max_in_store"]) & (df["shifts_in_store"] > 0)
    ).astype("int64")
    df.drop(columns=["_w_max_in_store"], inplace=True)

    # days_since_last_shift: gap from this worker's previous (any) shift planned_start
    prev_start = g_w["planned_start"].shift(1)
    delta = (df["planned_start"] - prev_start).dt.total_seconds() / 86400.0
    df["days_since_last_shift"] = delta.fillna(-1.0)

    # --- Row-local features --------------------------------------------------
    df["distance_km"] = [
        haversine_km(lat1, lon1, lat2, lon2)
        for lat1, lon1, lat2, lon2 in zip(
            df["worker_lat"].to_numpy(),
            df["worker_lon"].to_numpy(),
            df["store_lat"].to_numpy(),
            df["store_lon"].to_numpy(),
        )
    ]

    df["day_of_week"] = df["planned_start"].dt.dayofweek.astype("int64")
    df["start_hour"] = df["planned_start"].dt.hour.astype("int64")

    df["personal_mention"] = [
        int(detect_personal_mention(c, n, p))
        for c, n, p in zip(
            df["comment"].fillna("").to_numpy(),
            df["worker_full_name"].fillna("").to_numpy(),
            df["worker_phone"].fillna("").to_numpy(),
        )
    ]

    df["target"] = df["shift_success"].astype("int64")

    return df


def main() -> None:
    t0 = time.time()
    tables = load_data()
    df = build_dataset(tables)

    _log(
        "feature stats: "
        + ", ".join(
            f"{c}={df[c].mean():.3f}" for c in FEATURE_COLUMNS if df[c].dtype.kind in "iuf"
        )
    )

    X = df[FEATURE_COLUMNS].astype("float64").to_numpy()
    y = df["target"].to_numpy()
    _log(f"X shape={X.shape}, positive rate={y.mean():.4f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    _log("training RandomForest")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype("int64")
    roc_auc = float(roc_auc_score(y_test, proba))
    recall = float(recall_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))

    # Precision at top-10% confident.
    k = max(1, int(len(proba) * 0.10))
    top_idx = np.argsort(-proba)[:k]
    precision_at_10 = float(y_test[top_idx].mean())

    metrics = {
        "model_version": MODEL_VERSION,
        "roc_auc": roc_auc,
        "precision_at_10": precision_at_10,
        "recall": recall,
        "f1": f1,
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0]),
        "positive_rate": float(y.mean()),
        "feature_columns": FEATURE_COLUMNS,
        "feature_importances": dict(
            zip(FEATURE_COLUMNS, [float(v) for v in model.feature_importances_])
        ),
        "training_seconds": round(time.time() - t0, 2),
    }

    joblib.dump(model, MODEL_PATH)
    FEATURE_COLUMNS_PATH.write_text(json.dumps(FEATURE_COLUMNS, indent=2, ensure_ascii=False))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    _log(f"model -> {MODEL_PATH}")
    _log(f"feature_columns -> {FEATURE_COLUMNS_PATH}")
    _log(f"metrics -> {METRICS_PATH}")
    _log(
        "roc_auc={roc_auc:.4f} p@10={p10:.4f} recall={r:.4f} f1={f1:.4f}".format(
            roc_auc=roc_auc, p10=precision_at_10, r=recall, f1=f1
        )
    )
    _log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
