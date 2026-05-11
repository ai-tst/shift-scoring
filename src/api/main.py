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
    RequestLogItem,
    RequestLogsResponse,
    ScoreRequest,
    ScoreResponse,
    ShiftResponse,
    WorkerFeaturesResponse,
    WorkerResponse,
)
from fastapi import Query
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

@app.get("/logs", response_model=RequestLogsResponse)
def list_logs(
    worker_id: int | None = Query(None, description="Фильтр по worker_id"),
    shift_id: int | None = Query(None, description="Фильтр по shift_id"),
    limit: int = Query(50, ge=1, le=500, description="Сколько вернуть (max 500)"),
    offset: int = Query(0, ge=0, description="Сдвиг для пагинации"),
) -> RequestLogsResponse:
    """Просмотр request_logs с пагинацией и фильтрами."""
    if not _DB_AVAILABLE or SessionLocal is None:
        raise HTTPException(status_code=503, detail="db not initialized")

    from sqlalchemy import text

    where_parts: list[str] = []
    params: dict[str, object] = {"limit": limit, "offset": offset}
    if worker_id is not None:
        where_parts.append("worker_id = :worker_id")
        params["worker_id"] = worker_id
    if shift_id is not None:
        where_parts.append("shift_id = :shift_id")
        params["shift_id"] = shift_id
    where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    count_sql = f"SELECT count(*) FROM request_logs {where_sql}"
    rows_sql = f"""
        SELECT id, request_id, worker_id, shift_id, score, features,
               model_version, latency_ms, created_at
        FROM request_logs
        {where_sql}
        ORDER BY id DESC
        LIMIT :limit OFFSET :offset
    """

    with SessionLocal() as session:
        total = session.execute(text(count_sql), params).scalar() or 0
        rows = session.execute(text(rows_sql), params).mappings().all()

    items = [
        RequestLogItem(
            id=r["id"],
            request_id=str(r["request_id"]) if r["request_id"] is not None else None,
            worker_id=r["worker_id"],
            shift_id=r["shift_id"],
            score=r["score"],
            features=r["features"],
            model_version=r["model_version"],
            latency_ms=r["latency_ms"],
            created_at=r["created_at"],
        )
        for r in rows
    ]
    return RequestLogsResponse(total=total, limit=limit, offset=offset, items=items)



@app.get("/workers/{worker_id}", response_model=WorkerResponse)
def get_worker(worker_id: int) -> WorkerResponse:
    """Полная инфо по воркеру."""
    if not _DB_AVAILABLE or SessionLocal is None:
        raise HTTPException(status_code=503, detail="db not initialized")
    from sqlalchemy import text

    with SessionLocal() as session:
        row = session.execute(
            text(
                """
                SELECT worker_id, full_name, phone, current_lat, current_lon, registration_date
                FROM workers
                WHERE worker_id = :wid
                """
            ),
            {"wid": worker_id},
        ).mappings().first()

    if row is None:
        raise HTTPException(status_code=404, detail=f"worker {worker_id} not found")

    return WorkerResponse(
        worker_id=row["worker_id"],
        full_name=row["full_name"],
        phone=row["phone"],
        current_lat=row["current_lat"],
        current_lon=row["current_lon"],
        registration_date=str(row["registration_date"]) if row["registration_date"] else None,
    )


@app.get("/shifts/{shift_id}", response_model=ShiftResponse)
def get_shift(shift_id: int) -> ShiftResponse:
    """Полная инфо по смене с расшифровкой магазина и профессии."""
    if not _DB_AVAILABLE or SessionLocal is None:
        raise HTTPException(status_code=503, detail="db not initialized")
    from sqlalchemy import text

    with SessionLocal() as session:
        row = session.execute(
            text(
                """
                SELECT s.shift_id, s.store_id, s.profession_id, s.planned_start,
                       s.planned_payment, s.comment, s.status, s.created_at,
                       st.name AS store_name, st.type AS store_type,
                       st.lat AS store_lat, st.lon AS store_lon,
                       pr.name AS profession_name
                FROM shifts s
                LEFT JOIN stores st ON st.store_id = s.store_id
                LEFT JOIN professions pr ON pr.profession_id = s.profession_id
                WHERE s.shift_id = :sid
                """
            ),
            {"sid": shift_id},
        ).mappings().first()

    if row is None:
        raise HTTPException(status_code=404, detail=f"shift {shift_id} not found")

    return ShiftResponse(**dict(row))
