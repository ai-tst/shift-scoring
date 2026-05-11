"""Request logging into request_logs table. Best-effort: warns on DB error."""

import json

try:
    from src.api.db import SessionLocal  # type: ignore
    _DB_AVAILABLE = True
except Exception:  # ImportError or anything else from db init
    SessionLocal = None  # type: ignore
    _DB_AVAILABLE = False


def log_request(
    *,
    request_id,
    worker_id: int,
    shift_id: int,
    score: float,
    features: dict,
    model_version: str,
    latency_ms: int,
) -> None:
    """Append a row to request_logs. On any DB error, print a warning and continue."""
    if not _DB_AVAILABLE or SessionLocal is None:
        print(f"[log_request] db not initialized; skipping log for request_id={request_id}")
        return

    try:
        from sqlalchemy import text

        with SessionLocal() as session:
            session.execute(
                text(
                    """
                    INSERT INTO request_logs
                        (request_id, worker_id, shift_id, score, features, model_version, latency_ms)
                    VALUES
                        (:request_id, :worker_id, :shift_id, :score, :features, :model_version, :latency_ms)
                    """
                ),
                {
                    "request_id": str(request_id),
                    "worker_id": worker_id,
                    "shift_id": shift_id,
                    "score": score,
                    "features": json.dumps(features),
                    "model_version": model_version,
                    "latency_ms": latency_ms,
                },
            )
            session.commit()
    except Exception as e:
        print(f"[log_request] WARNING: failed to write request log: {e!r}")
