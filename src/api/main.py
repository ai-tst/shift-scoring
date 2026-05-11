"""FastAPI app for shift-scoring service. Real inference path (Phase 3)."""

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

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
from src.api.scoring import MODEL_VERSION, score_batch_pairs, score_pair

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
    status = _db_status()
    print(f"[startup] db status: {status}, model_version: {MODEL_VERSION}")
    yield


app = FastAPI(title="shift-scoring", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_version=MODEL_VERSION, db=_db_status())


@app.post("/score/online", response_model=ScoreResponse)
def score_online(req: ScoreRequest) -> ScoreResponse:
    request_id = uuid.uuid4()
    start = time.perf_counter()
    score, features = score_pair(req.worker_id, req.shift_id)
    latency_ms = int((time.perf_counter() - start) * 1000)

    if score is None:
        # Still log the miss so we can see noisy clients.
        log_request(
            request_id=request_id,
            worker_id=req.worker_id,
            shift_id=req.shift_id,
            score=None,
            features={},
            model_version=MODEL_VERSION,
            latency_ms=latency_ms,
        )
        raise HTTPException(status_code=404, detail="worker or shift not found")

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
    start = time.perf_counter()
    pairs = [(p.worker_id, p.shift_id) for p in req.pairs]
    scored = score_batch_pairs(pairs)
    total_latency_ms = int((time.perf_counter() - start) * 1000)
    # Amortise total latency across all rows for per-pair logging.
    per_row_latency = (total_latency_ms // max(len(scored), 1)) if scored else 0

    results: list[BatchScoreItem] = []
    for wid, sid, score, features in scored:
        log_request(
            request_id=uuid.uuid4(),
            worker_id=wid,
            shift_id=sid,
            score=score,
            features=features or {},
            model_version=MODEL_VERSION,
            latency_ms=per_row_latency,
        )
        results.append(BatchScoreItem(worker_id=wid, shift_id=sid, score=score))
    return BatchScoreResponse(results=results)


@app.get("/features/{worker_id}", response_model=WorkerFeaturesResponse)
def features(worker_id: int) -> WorkerFeaturesResponse:
    if not _DB_AVAILABLE or SessionLocal is None:
        raise HTTPException(status_code=503, detail="db not initialized")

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

    if row is None:
        raise HTTPException(status_code=404, detail=f"worker {worker_id} not found")

    shifts_total, days_since_last_shift, last_active_date = row
    return WorkerFeaturesResponse(
        worker_id=worker_id,
        shifts_total=shifts_total or 0,
        days_since_last_shift=days_since_last_shift,
        last_active_date=str(last_active_date) if last_active_date is not None else None,
    )
