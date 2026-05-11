from pydantic import BaseModel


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
