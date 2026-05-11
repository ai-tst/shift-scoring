from datetime import datetime
from pydantic import BaseModel
from typing import Any


class ScoreRequest(BaseModel):
    worker_id: int
    shift_id: int


class ScoreResponse(BaseModel):
    worker_id: int
    shift_id: int
    score: float | None = None
    features_used: dict | None = None
    latency_ms: int


class BatchScoreRequest(BaseModel):
    pairs: list[ScoreRequest]


class BatchScoreItem(BaseModel):
    worker_id: int
    shift_id: int
    score: float | None = None


class BatchScoreResponse(BaseModel):
    results: list[BatchScoreItem]


class WorkerFeaturesResponse(BaseModel):
    worker_id: int
    shifts_total: int = 0
    days_since_last_shift: int | None = None
    last_active_date: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_version: str
    db: str


class RequestLogItem(BaseModel):
    id: int
    request_id: str | None = None
    worker_id: int | None = None
    shift_id: int | None = None
    score: float | None = None
    features: dict[str, Any] | None = None
    model_version: str | None = None
    latency_ms: int | None = None
    created_at: datetime


class RequestLogsResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[RequestLogItem]



class WorkerResponse(BaseModel):
    worker_id: int
    full_name: str | None = None
    phone: str | None = None
    current_lat: float | None = None
    current_lon: float | None = None
    registration_date: str | None = None


class ShiftResponse(BaseModel):
    shift_id: int
    store_id: int
    profession_id: int
    store_name: str | None = None
    store_type: str | None = None
    store_lat: float | None = None
    store_lon: float | None = None
    profession_name: str | None = None
    planned_start: datetime | None = None
    planned_payment: float | None = None
    comment: str | None = None
    status: str | None = None
    created_at: datetime | None = None
