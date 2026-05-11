"""FastAPI skeleton for shift-scoring service. Stubs only; real inference in Phase 3."""

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.logger import log_request
from src.api.schemas import (
    BatchScoreItem,
    BatchScoreRequest,
    BatchScoreResponse,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
    WorkerFeaturesResponse,
)
from src.api.scoring import MODEL_VERSION, score_pair

try:
    from src.api.db import SessionLocal  # type: ignore
    _DB_AVAILABLE = True
except Exception:
    SessionLocal = None  # type: ignore
    _DB_AVAILABLE = False


def _db_status() -> str:
    """Return 'ok' / 'error' / 'not_initialized' after a SELECT 1 probe."""
    if not _DB_AVAILABLE or SessionLocal is None:
        return "not_initialized"
    try:
        from sqlalchemy import text

        with SessionLocal() as session:
            session.execute(text("SELECT 1"))
        return "ok"
    except Exception as e:
        print(f"[db] health check failed: {e!r}")
        return "error"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Health-check DB at startup; model will be loaded in Phase 3.
    status = _db_status()
    print(f"[startup] db status: {status}, model_version: {MODEL_VERSION}")
    yield


app = FastAPI(title="shift-scoring", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_version=MODEL_VERSION, db=_db_status())


@app.post("/score/online", response_model=ScoreResponse)
def score_online(req: ScoreRequest) -> ScoreResponse:
    request_id = uuid.uuid4()
    start = time.perf_counter()
    score, features = score_pair(req.worker_id, req.shift_id)
    latency_ms = int((time.perf_counter() - start) * 1000)
    log_request(
        request_id=request_id,
        worker_id=req.worker_id,
        shift_id=req.shift_id,
        score=score,
        features=features,
        model_version=MODEL_VERSION,
        latency_ms=latency_ms,
    )
    return ScoreResponse(
        worker_id=req.worker_id,
        shift_id=req.shift_id,
        score=score,
        features_used=features,
        latency_ms=latency_ms,
    )


@app.post("/score/batch", response_model=BatchScoreResponse)
def score_batch(req: BatchScoreRequest) -> BatchScoreResponse:
    results: list[BatchScoreItem] = []
    for pair in req.pairs:
        request_id = uuid.uuid4()
        start = time.perf_counter()
        score, features = score_pair(pair.worker_id, pair.shift_id)
        latency_ms = int((time.perf_counter() - start) * 1000)
        log_request(
            request_id=request_id,
            worker_id=pair.worker_id,
            shift_id=pair.shift_id,
            score=score,
            features=features,
            model_version=MODEL_VERSION,
            latency_ms=latency_ms,
        )
        results.append(
            BatchScoreItem(
                worker_id=pair.worker_id,
                shift_id=pair.shift_id,
                score=score,
            )
        )
    return BatchScoreResponse(results=results)


@app.get("/features/{worker_id}", response_model=WorkerFeaturesResponse)
def features(worker_id: int) -> WorkerFeaturesResponse:
    if not _DB_AVAILABLE or SessionLocal is None:
        print(f"[features] WARNING: db not initialized; returning zeros for worker_id={worker_id}")
        return WorkerFeaturesResponse(worker_id=worker_id)

    try:
        from sqlalchemy import text

        with SessionLocal() as session:
            row = session.execute(
                text(
                    """
                    SELECT shifts_total, days_since_last_shift, last_active_date
                    FROM worker_features
                    WHERE worker_id = :worker_id
                    """
                ),
                {"worker_id": worker_id},
            ).first()
    except Exception as e:
        print(f"[features] WARNING: db read failed for worker_id={worker_id}: {e!r}")
        return WorkerFeaturesResponse(worker_id=worker_id)

    if row is None:
        print(f"[features] WARNING: no row for worker_id={worker_id}; returning zeros")
        return WorkerFeaturesResponse(worker_id=worker_id)

    shifts_total, days_since_last_shift, last_active_date = row
    return WorkerFeaturesResponse(
        worker_id=worker_id,
        shifts_total=shifts_total or 0,
        days_since_last_shift=days_since_last_shift,
        last_active_date=str(last_active_date) if last_active_date is not None else None,
    )
