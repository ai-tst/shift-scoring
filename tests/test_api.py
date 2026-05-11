import pytest
from httpx import AsyncClient, ASGITransport
from sqlalchemy import text

from src.api.main import app
from src.api.db import SessionLocal


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["db"] == "ok"
    assert body["model_version"]


@pytest.mark.asyncio
async def test_features_existing(client):
    r = await client.get("/features/1")
    assert r.status_code == 200
    body = r.json()
    assert body["worker_id"] == 1


@pytest.mark.asyncio
async def test_features_missing(client):
    r = await client.get("/features/99999999")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_score_online(client):
    r = await client.post("/score/online", json={"worker_id": 1, "shift_id": 1})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["score"] <= 1.0
    assert body["score"] != 0.5
    assert len(body["features_used"]) == 10
    assert body["latency_ms"] >= 0


@pytest.mark.asyncio
async def test_score_online_missing(client):
    r = await client.post("/score/online", json={"worker_id": 99999, "shift_id": 99999})
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_score_batch(client):
    pairs = [{"worker_id": i, "shift_id": 1} for i in range(1, 6)]
    r = await client.post("/score/batch", json={"pairs": pairs})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 5
    scores = [it["score"] for it in body["results"] if it["score"] is not None]
    assert len(scores) == 5
    assert len(set(round(s, 4) for s in scores)) >= 2


@pytest.mark.asyncio
async def test_score_batch_partial(client):
    pairs = [{"worker_id": 1, "shift_id": 1}, {"worker_id": 99999, "shift_id": 99999}]
    r = await client.post("/score/batch", json={"pairs": pairs})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 2
    found = [it for it in body["results"] if it["score"] is not None]
    not_found = [it for it in body["results"] if it["score"] is None]
    assert len(found) == 1 and len(not_found) == 1


@pytest.mark.asyncio
async def test_request_logging(client):
    with SessionLocal() as session:
        before = session.execute(text("SELECT count(*) FROM request_logs")).scalar()

    await client.post("/score/online", json={"worker_id": 2, "shift_id": 2})

    with SessionLocal() as session:
        after = session.execute(text("SELECT count(*) FROM request_logs")).scalar()

    assert after > before, "request_logs should grow after /score/online"
