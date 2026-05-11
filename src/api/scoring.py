"""Real model inference for shift scoring.

Loads the trained joblib model once at import time and exposes synchronous
``score_pair`` / ``score_batch_pairs`` helpers backed by a single SQL fetch
per call/batch.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sqlalchemy import text

from src.api.db import SessionLocal
from src.ml.features import FEATURE_COLUMNS, detect_personal_mention, haversine_km

# Load model + metadata once at module import.
ML_DIR = Path(__file__).resolve().parent.parent / "ml"
_model = joblib.load(ML_DIR / "model.pkl")
_metrics = json.loads((ML_DIR / "metrics.json").read_text())
MODEL_VERSION = _metrics.get("model_version", "v1.0.0")


_SINGLE_SQL = text(
    """
    SELECT
        w.worker_id, w.full_name, w.phone, w.current_lat, w.current_lon,
        s.shift_id, s.store_id, s.profession_id,
        s.planned_start, s.planned_payment, s.comment,
        st.lat AS store_lat, st.lon AS store_lon,
        wf.shifts_total, wf.days_since_last_shift,
        COALESCE(wsf.shifts_count, 0)        AS shifts_in_store,
        COALESCE(wsf.is_favorite, false)     AS is_favorite_in_store,
        COALESCE(wpf.shifts_count, 0)        AS shifts_in_profession,
        COALESCE(wspf.shifts_count, 0)       AS shifts_in_store_profession
    FROM workers w
    CROSS JOIN shifts s
    JOIN stores st ON st.store_id = s.store_id
    LEFT JOIN worker_features                 wf   ON wf.worker_id   = w.worker_id
    LEFT JOIN worker_store_features           wsf  ON wsf.worker_id  = w.worker_id
                                                   AND wsf.store_id   = s.store_id
    LEFT JOIN worker_profession_features      wpf  ON wpf.worker_id  = w.worker_id
                                                   AND wpf.profession_id = s.profession_id
    LEFT JOIN worker_store_profession_features wspf ON wspf.worker_id = w.worker_id
                                                    AND wspf.store_id = s.store_id
                                                    AND wspf.profession_id = s.profession_id
    WHERE w.worker_id = :worker_id AND s.shift_id = :shift_id
    LIMIT 1
    """
)


_BATCH_SQL = text(
    """
    SELECT
        w.worker_id, w.full_name, w.phone, w.current_lat, w.current_lon,
        s.shift_id, s.store_id, s.profession_id,
        s.planned_start, s.planned_payment, s.comment,
        st.lat AS store_lat, st.lon AS store_lon,
        wf.days_since_last_shift,
        COALESCE(wsf.shifts_count, 0)        AS shifts_in_store,
        COALESCE(wsf.is_favorite, false)     AS is_favorite_in_store,
        COALESCE(wpf.shifts_count, 0)        AS shifts_in_profession,
        COALESCE(wspf.shifts_count, 0)       AS shifts_in_store_profession
    FROM workers w
    CROSS JOIN shifts s
    JOIN stores st ON st.store_id = s.store_id
    LEFT JOIN worker_features                 wf   ON wf.worker_id   = w.worker_id
    LEFT JOIN worker_store_features           wsf  ON wsf.worker_id  = w.worker_id
                                                   AND wsf.store_id   = s.store_id
    LEFT JOIN worker_profession_features      wpf  ON wpf.worker_id  = w.worker_id
                                                   AND wpf.profession_id = s.profession_id
    LEFT JOIN worker_store_profession_features wspf ON wspf.worker_id = w.worker_id
                                                    AND wspf.store_id = s.store_id
                                                    AND wspf.profession_id = s.profession_id
    WHERE w.worker_id = ANY(:wids) AND s.shift_id = ANY(:sids)
    """
)


def _row_to_features(row) -> dict:
    distance_km = haversine_km(
        row["current_lat"], row["current_lon"], row["store_lat"], row["store_lon"]
    )
    personal_mention = detect_personal_mention(
        row["comment"] or "", row["full_name"] or "", row["phone"] or ""
    )
    planned_start = row["planned_start"]
    return {
        "shifts_in_store":            int(row["shifts_in_store"]),
        "shifts_in_profession":       int(row["shifts_in_profession"]),
        "shifts_in_store_profession": int(row["shifts_in_store_profession"]),
        "is_favorite_in_store":       int(bool(row["is_favorite_in_store"])),
        "days_since_last_shift":      int(row["days_since_last_shift"] or 999),
        "distance_km":                round(distance_km, 3),
        "planned_payment":            float(row["planned_payment"]),
        "day_of_week":                planned_start.weekday(),
        "start_hour":                 planned_start.hour,
        "personal_mention":           int(bool(personal_mention)),
    }


def score_pair(worker_id: int, shift_id: int) -> tuple[float | None, dict | None]:
    """Score a single (worker, shift) pair.

    Returns ``(score, features)`` or ``(None, None)`` if either side is missing.
    """
    with SessionLocal() as session:
        row = session.execute(
            _SINGLE_SQL, {"worker_id": worker_id, "shift_id": shift_id}
        ).mappings().first()
    if row is None:
        return None, None

    features = _row_to_features(row)
    X = np.array([[features[c] for c in FEATURE_COLUMNS]], dtype=float)
    score = float(_model.predict_proba(X)[0, 1])
    return score, features


def score_batch_pairs(
    pairs: list[tuple[int, int]],
) -> list[tuple[int, int, float | None, dict | None]]:
    """Vectorised batch scoring — one SQL fetch, one ``predict_proba`` call.

    Preserves input ordering. Missing pairs come back as ``(wid, sid, None, None)``.
    """
    if not pairs:
        return []

    worker_ids = list({p[0] for p in pairs})
    shift_ids = list({p[1] for p in pairs})

    with SessionLocal() as session:
        rows = session.execute(
            _BATCH_SQL, {"wids": worker_ids, "sids": shift_ids}
        ).mappings().all()

    idx = {(r["worker_id"], r["shift_id"]): r for r in rows}

    feats_matrix: list[list[float]] = []
    feats_dicts: list[dict] = []
    placeholders: list[tuple[int, int, bool]] = []
    for wid, sid in pairs:
        r = idx.get((wid, sid))
        if r is None:
            placeholders.append((wid, sid, False))
            continue
        f = _row_to_features(r)
        feats_matrix.append([f[c] for c in FEATURE_COLUMNS])
        feats_dicts.append(f)
        placeholders.append((wid, sid, True))

    if feats_matrix:
        scores = _model.predict_proba(np.array(feats_matrix, dtype=float))[:, 1]
    else:
        scores = np.array([], dtype=float)

    out: list[tuple[int, int, float | None, dict | None]] = []
    score_iter = iter(scores)
    feat_iter = iter(feats_dicts)
    for wid, sid, ok in placeholders:
        if not ok:
            out.append((wid, sid, None, None))
        else:
            out.append((wid, sid, float(next(score_iter)), next(feat_iter)))
    return out
