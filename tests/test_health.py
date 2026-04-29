from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_liveness(test_client: AsyncClient) -> None:
    """GET /api/v1/health returns 200 with status=ok."""
    response = await test_client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_health_readiness(test_client: AsyncClient) -> None:
    """GET /api/v1/health/ready returns 200 with status=ready when graph is compiled."""
    response = await test_client.get("/api/v1/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"


@pytest.mark.asyncio
async def test_health_request_id_header(test_client: AsyncClient) -> None:
    """The X-Request-ID header is echoed back (or generated) on every response."""
    custom_id = "test-request-id-123"
    response = await test_client.get(
        "/api/v1/health",
        headers={"X-Request-ID": custom_id},
    )
    assert response.status_code == 200
    assert response.headers.get("x-request-id") == custom_id


@pytest.mark.asyncio
async def test_health_generates_request_id(test_client: AsyncClient) -> None:
    """When no X-Request-ID is provided, one is generated."""
    response = await test_client.get("/api/v1/health")
    assert response.status_code == 200
    rid = response.headers.get("x-request-id")
    assert rid is not None and len(rid) > 0
