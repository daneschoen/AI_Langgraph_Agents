from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_create_run_returns_201(test_client: AsyncClient) -> None:
    """POST /api/v1/runs creates a run and returns 201 with a RunDetail body."""
    response = await test_client.post(
        "/api/v1/runs",
        json={"query": "What are the latest trends in quantum computing?"},
    )
    assert response.status_code == 201
    data = response.json()
    assert "run_id" in data
    assert "thread_id" in data
    assert data["query"] == "What are the latest trends in quantum computing?"
    assert data["status"] in ("PENDING", "RUNNING")


@pytest.mark.asyncio
async def test_create_run_with_thread_id(test_client: AsyncClient) -> None:
    """POST /api/v1/runs accepts an explicit thread_id."""
    thread_id = "my-custom-thread-001"
    response = await test_client.post(
        "/api/v1/runs",
        json={"query": "Explain large language models.", "thread_id": thread_id},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["thread_id"] == thread_id


@pytest.mark.asyncio
async def test_get_run_returns_200(test_client: AsyncClient) -> None:
    """GET /api/v1/runs/{run_id} returns 200 with RunDetail."""
    # First create a run
    create_resp = await test_client.post(
        "/api/v1/runs",
        json={"query": "History of artificial intelligence"},
    )
    assert create_resp.status_code == 201
    run_id = create_resp.json()["run_id"]

    get_resp = await test_client.get(f"/api/v1/runs/{run_id}")
    assert get_resp.status_code == 200
    data = get_resp.json()
    assert data["run_id"] == run_id


@pytest.mark.asyncio
async def test_get_run_not_found(test_client: AsyncClient) -> None:
    """GET /api/v1/runs/{run_id} returns 404 for an unknown run_id."""
    response = await test_client.get("/api/v1/runs/nonexistent-run-id-xyz")
    assert response.status_code == 404
    data = response.json()
    assert data["code"] == "RUN_NOT_FOUND"


@pytest.mark.asyncio
async def test_list_runs_returns_200(test_client: AsyncClient) -> None:
    """GET /api/v1/runs returns 200 with a paginated list."""
    response = await test_client.get("/api/v1/runs", params={"skip": 0, "limit": 5})
    assert response.status_code == 200
    data = response.json()
    assert "items" in data
    assert "total" in data
    assert isinstance(data["items"], list)


@pytest.mark.asyncio
async def test_approve_wrong_status_returns_409(test_client: AsyncClient) -> None:
    """POST /api/v1/runs/{run_id}/approve returns 409 when status != AWAITING_APPROVAL."""
    # Create a fresh run (it will be in PENDING/RUNNING, not AWAITING_APPROVAL)
    create_resp = await test_client.post(
        "/api/v1/runs",
        json={"query": "Test approve on wrong status"},
    )
    assert create_resp.status_code == 201
    run_id = create_resp.json()["run_id"]

    # Force the run into RUNNING state by patching store
    from app.services.run_service import get_run_store

    store = get_run_store()
    record = store._runs.get(run_id)
    if record:
        from app.models.responses import RunStatus
        record.status = RunStatus.RUNNING

    approve_resp = await test_client.post(
        f"/api/v1/runs/{run_id}/approve",
        json={},
    )
    assert approve_resp.status_code == 409
    data = approve_resp.json()
    assert data["code"] == "INVALID_RUN_STATE"


@pytest.mark.asyncio
async def test_stream_returns_event_stream_content_type(test_client: AsyncClient) -> None:
    """GET /api/v1/runs/{run_id}/stream returns text/event-stream content type."""
    create_resp = await test_client.post(
        "/api/v1/runs",
        json={"query": "Stream content type test"},
    )
    assert create_resp.status_code == 201
    run_id = create_resp.json()["run_id"]

    # We don't need to consume the full stream; just check the content-type header
    async with test_client.stream("GET", f"/api/v1/runs/{run_id}/stream") as stream_resp:
        assert "text/event-stream" in stream_resp.headers.get("content-type", "")


@pytest.mark.asyncio
async def test_reject_run_wrong_status_returns_409(test_client: AsyncClient) -> None:
    """POST /api/v1/runs/{run_id}/reject returns 409 when status != AWAITING_APPROVAL."""
    create_resp = await test_client.post(
        "/api/v1/runs",
        json={"query": "Test reject on wrong status"},
    )
    assert create_resp.status_code == 201
    run_id = create_resp.json()["run_id"]

    # Force the run into RUNNING state
    from app.services.run_service import get_run_store
    from app.models.responses import RunStatus

    store = get_run_store()
    record = store._runs.get(run_id)
    if record:
        record.status = RunStatus.RUNNING

    reject_resp = await test_client.post(
        f"/api/v1/runs/{run_id}/reject",
        json={"feedback": "Not good enough"},
    )
    assert reject_resp.status_code == 409


@pytest.mark.asyncio
async def test_report_not_available_returns_404(test_client: AsyncClient) -> None:
    """GET /api/v1/runs/{run_id}/report returns 404 if the run is not COMPLETED."""
    create_resp = await test_client.post(
        "/api/v1/runs",
        json={"query": "Report not ready test"},
    )
    assert create_resp.status_code == 201
    run_id = create_resp.json()["run_id"]

    # Force the run into RUNNING (no report yet)
    from app.services.run_service import get_run_store
    from app.models.responses import RunStatus

    store = get_run_store()
    record = store._runs.get(run_id)
    if record:
        record.status = RunStatus.RUNNING
        record.final_report = None

    report_resp = await test_client.get(f"/api/v1/runs/{run_id}/report")
    assert report_resp.status_code == 404
