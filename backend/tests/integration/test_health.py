
"""
ChessDNA AI — API Integration Tests
===================================

Tests the FastAPI application foundation.

Coverage:
- Application metadata
- Liveness endpoint
- API documentation
- OpenAPI schema registration
- Request ID generation
- Security headers
- Allowed CORS origins
- Rejected CORS origins
- Unknown endpoints

All tests use an in-memory ASGI transport.

No running server, external database, or API key is required.
"""

import re

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


# ============================================================
# Test Fixtures
# ============================================================

@pytest.fixture
def test_app() -> FastAPI:
    """
    Create an isolated FastAPI application for each test.

    Explicit settings make tests independent of the
    developer's local .env configuration.
    """

    settings = Settings(
        _env_file=None,
        app_name="ChessDNA AI",
        app_version="0.1.0",
        environment="test",
        debug=False,
        api_v1_prefix="/api/v1",
        cors_origins="http://localhost:5173",
        log_level="WARNING",
    )

    return create_app(settings)


@pytest.fixture
def client(test_app: FastAPI) -> AsyncClient:
    """
    Return an HTTP client connected directly to FastAPI.

    Requests execute within the Python process.

    raise_app_exceptions=False allows tests to inspect
    HTTP 500 responses rather than crashing immediately.
    """

    transport = ASGITransport(
        app=test_app,
        raise_app_exceptions=False,
    )

    return AsyncClient(
        transport=transport,
        base_url="http://testserver",
        timeout=10.0,
    )


# ============================================================
# Application Metadata Tests
# ============================================================

@pytest.mark.asyncio
async def test_root_endpoint(
    client: AsyncClient,
) -> None:
    """Root endpoint should return valid app metadata."""

    async with client as api:
        response = await api.get("/")

    assert response.status_code == 200

    payload = response.json()

    assert payload["name"] == "ChessDNA AI"
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "test"
    assert payload["api_prefix"] == "/api/v1"
    assert payload["documentation"] == "/docs"

    assert isinstance(payload["description"], str)
    assert len(payload["description"]) > 0


# ============================================================
# Health Check Tests
# ============================================================

@pytest.mark.asyncio
async def test_liveness_endpoint(
    client: AsyncClient,
) -> None:
    """
    Liveness should return HTTP 200 and a valid response.

    It must not require the database or chess engine.
    """

    async with client as api:
        response = await api.get(
            "/api/v1/health/live"
        )

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "service": "ChessDNA AI",
        "version": "0.1.0",
    }


# ============================================================
# Documentation Tests
# ============================================================

@pytest.mark.asyncio
async def test_swagger_documentation(
    client: AsyncClient,
) -> None:
    """Swagger UI should be available."""

    async with client as api:
        response = await api.get("/docs")

    assert response.status_code == 200

    assert "text/html" in response.headers[
        "content-type"
    ]

    assert "Swagger UI" in response.text


@pytest.mark.asyncio
async def test_openapi_schema(
    client: AsyncClient,
) -> None:
    """
    OpenAPI should include the registered API endpoints.
    """

    async with client as api:
        response = await api.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["title"] == "ChessDNA AI"
    assert schema["info"]["version"] == "0.1.0"

    assert "/api/v1/health/live" in schema["paths"]
    assert "/" in schema["paths"]

    health_endpoint = schema["paths"][
        "/api/v1/health/live"
    ]

    assert "get" in health_endpoint


# ============================================================
# Request Tracking Tests
# ============================================================

@pytest.mark.asyncio
async def test_request_id_header(
    client: AsyncClient,
) -> None:
    """
    Each HTTP request should receive a unique request ID.
    """

    async with client as api:
        first_response = await api.get("/")
        second_response = await api.get("/")

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    first_id = first_response.headers.get(
        "x-request-id"
    )

    second_id = second_response.headers.get(
        "x-request-id"
    )

    assert first_id is not None
    assert second_id is not None

    # UUID4 hexadecimal strings contain 32 characters.
    assert re.fullmatch(
        r"[0-9a-f]{32}",
        first_id,
    )

    assert re.fullmatch(
        r"[0-9a-f]{32}",
        second_id,
    )

    assert first_id != second_id


# ============================================================
# Security Header Tests
# ============================================================

@pytest.mark.asyncio
async def test_security_headers(
    client: AsyncClient,
) -> None:
    """
    Verify the basic content-type protection header.
    """

    async with client as api:
        response = await api.get("/")

    assert response.status_code == 200

    assert response.headers.get(
        "x-content-type-options"
    ) == "nosniff"


# ============================================================
# CORS Tests
# ============================================================

@pytest.mark.asyncio
async def test_allowed_cors_origin(
    client: AsyncClient,
) -> None:
    """Configured frontend origins should be allowed."""

    async with client as api:
        response = await api.options(
            "/api/v1/health/live",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.status_code == 200

    assert response.headers.get(
        "access-control-allow-origin"
    ) == "http://localhost:5173"


@pytest.mark.asyncio
async def test_disallowed_cors_origin(
    client: AsyncClient,
) -> None:
    """
    Untrusted origins must not receive CORS approval.

    CORS is a browser access-control mechanism.
    It is not a replacement for backend authentication.
    """

    async with client as api:
        response = await api.options(
            "/api/v1/health/live",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.status_code == 400

    assert response.headers.get(
        "access-control-allow-origin"
    ) is None


# ============================================================
# Unknown Endpoint Test
# ============================================================

@pytest.mark.asyncio
async def test_unknown_endpoint_returns_404(
    client: AsyncClient,
) -> None:
    """Unknown API routes should return HTTP 404."""

    async with client as api:
        response = await api.get(
            "/api/v1/does-not-exist"
        )

    assert response.status_code == 404

    assert response.json()["detail"] == "Not Found"


# ============================================================
# End of integration tests
# ============================================================
