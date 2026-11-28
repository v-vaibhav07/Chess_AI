
"""
ChessDNA AI — Player Profile API Tests
=====================================

HTTP-level integration tests for:

    POST  /api/v1/players/me
    GET   /api/v1/players/me
    PATCH /api/v1/players/me

Tests cover:
- Route registration and OpenAPI security
- Authentication requirements
- Authenticated profile retrieval
- Missing profiles
- Profile creation
- Duplicate profile conflicts
- Partial profile updates
- Training preference updates
- Empty updates
- Input validation
- Owner-scoped SQL queries

Test isolation:
- No actual Supabase connection
- No actual JWKS requests
- No actual database writes
- No real authentication tokens

Authentication and persistence dependencies are
overridden only inside the test application.

Real JWT verification, database constraints, and RLS
require separate integration/security tests.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import (
    AsyncMock,
    MagicMock,
)
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from httpx import (
    ASGITransport,
    AsyncClient,
    Response,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.core.config import Settings
from app.core.security import AuthenticatedUser
from app.db.models.user import UserProfile
from app.db.session import get_db_session
from app.main import create_app
from app.schemas.player import TrainingPreferences


# ============================================================
# Test Constants
# ============================================================

USER_ID = UUID(
    "11111111-1111-4111-8111-111111111111"
)

API_PATH = "/api/v1/players/me"

NOW = datetime(
    2026,
    1,
    1,
    tzinfo=timezone.utc,
)


# ============================================================
# Application Fixture
# ============================================================

@pytest.fixture
def test_app() -> FastAPI:
    """
    Create an isolated FastAPI application.

    Local .env values are intentionally disabled.
    No production database is accessed.
    """

    settings = Settings(
        _env_file=None,
        app_name="ChessDNA AI",
        app_version="0.1.0",
        environment="test",
        debug=False,
        api_v1_prefix="/api/v1",
        cors_origins="http://localhost:5173",
        database_url=None,
        supabase_url=None,
        log_level="WARNING",
    )

    return create_app(settings)


# ============================================================
# Test Helpers
# ============================================================

def make_profile(
    *,
    user_id: UUID = USER_ID,
    display_name: str = "Chess Player",
    chesscom_username: str | None = "test_player",
    preferences: dict[str, Any] | None = None,
) -> UserProfile:
    """
    Construct a mapped profile instance for testing.

    It is not inserted into PostgreSQL.
    """

    if preferences is None:
        preferences = (
            TrainingPreferences().model_dump()
        )

    return UserProfile(
        id=user_id,
        display_name=display_name,
        chesscom_username=chesscom_username,
        training_preferences=preferences,
        created_at=NOW,
        updated_at=NOW,
    )


def make_result(value: Any) -> MagicMock:
    """
    Mock the scalar result from SQLAlchemy execute().
    """

    result = MagicMock()

    result.scalar_one_or_none.return_value = value

    return result


def authenticated_session(
    application: FastAPI,
) -> AsyncMock:
    """
    Override authentication and database dependencies.

    The authenticated user's identity is supplied
    by a controlled test fixture.

    This is suitable for testing API business logic,
    not JWT cryptographic verification.
    """

    session = AsyncMock(spec=AsyncSession)

    authenticated_user = AuthenticatedUser(
        id=USER_ID,
        role="authenticated",
        audience="authenticated",
        issuer=(
            "https://test-project.supabase.co/auth/v1"
        ),
    )

    async def override_current_user() -> AuthenticatedUser:
        return authenticated_user

    async def override_db_session():
        yield session

    application.dependency_overrides[
        get_current_user
    ] = override_current_user

    application.dependency_overrides[
        get_db_session
    ] = override_db_session

    return session


async def send_request(
    application: FastAPI,
    method: str,
    path: str,
    **kwargs: Any,
) -> Response:
    """
    Send one HTTP request to the in-memory application.

    No external server is started.
    """

    transport = ASGITransport(
        app=application,
        raise_app_exceptions=False,
    )

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
        timeout=10.0,
    ) as client:
        return await client.request(
            method,
            path,
            **kwargs,
        )


# ============================================================
# Route Registration
# ============================================================

@pytest.mark.asyncio
async def test_player_routes_are_registered(
    test_app: FastAPI,
) -> None:
    """All three routes must appear in OpenAPI."""

    response = await send_request(
        test_app,
        "GET",
        "/openapi.json",
    )

    assert response.status_code == 200

    schema = response.json()

    assert API_PATH in schema["paths"]

    methods = schema["paths"][API_PATH]

    assert {"get", "post", "patch"}.issubset(
        methods.keys()
    )

    for method in ("get", "post", "patch"):
        operation = methods[method]

        assert operation.get("security")

    assert "SupabaseAccessToken" in (
        schema["components"]["securitySchemes"]
    )


# ============================================================
# Authentication Requirements
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,payload",
    [
        ("GET", None),
        ("POST", {}),
        ("PATCH", {}),
    ],
)
async def test_anonymous_requests_are_rejected(
    test_app: FastAPI,
    method: str,
    payload: dict | None,
) -> None:
    """
    Protected operations must reject missing tokens.

    No authentication override is installed.
    """

    response = await send_request(
        test_app,
        method,
        API_PATH,
        json=payload,
    )

    assert response.status_code == 401

    assert response.headers.get(
        "www-authenticate"
    ) == "Bearer"


# ============================================================
# Authenticated Profile Retrieval
# ============================================================

@pytest.mark.asyncio
async def test_get_my_profile(
    test_app: FastAPI,
) -> None:
    """A user can retrieve their own profile."""

    session = authenticated_session(test_app)

    profile = make_profile()

    session.execute.return_value = make_result(
        profile
    )

    response = await send_request(
        test_app,
        "GET",
        API_PATH,
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["id"] == str(USER_ID)

    assert payload["display_name"] == (
        "Chess Player"
    )

    assert payload["chesscom_username"] == (
        "test_player"
    )

    assert (
        payload["training_preferences"]["difficulty"]
        == "adaptive"
    )

    session.execute.assert_awaited_once()

    # Verify that the SQL statement is scoped
    # to the authenticated user's UUID.
    statement = session.execute.await_args.args[0]

    parameters = statement.compile().params

    assert USER_ID in parameters.values()

    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_profile_returns_404(
    test_app: FastAPI,
) -> None:
    """A missing profile must produce HTTP 404."""

    session = authenticated_session(test_app)

    session.execute.return_value = make_result(
        None
    )

    response = await send_request(
        test_app,
        "GET",
        API_PATH,
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Player profile not found."
    )


# ============================================================
# Profile Creation
# ============================================================

@pytest.mark.asyncio
async def test_create_my_profile(
    test_app: FastAPI,
) -> None:
    """Authenticated users can create their profile."""

    session = authenticated_session(test_app)

    preferences = TrainingPreferences(
        training_focus="tactics",
    ).model_dump()

    profile = make_profile(
        display_name="New Player",
        chesscom_username="new_player",
        preferences=preferences,
    )

    # First execute: INSERT ... RETURNING id
    # Second execute: SELECT created profile
    session.execute.side_effect = [
        make_result(USER_ID),
        make_result(profile),
    ]

    response = await send_request(
        test_app,
        "POST",
        API_PATH,
        json={
            "display_name": "New Player",
            "chesscom_username": "new_player",
            "training_preferences": {
                "training_focus": "tactics"
            },
        },
    )

    assert response.status_code == 201

    payload = response.json()

    assert payload["id"] == str(USER_ID)

    assert payload["display_name"] == (
        "New Player"
    )

    assert (
        payload["training_preferences"][
            "training_focus"
        ]
        == "tactics"
    )

    assert session.execute.await_count == 2

    session.commit.assert_awaited_once()

    insert_statement = (
        session.execute.await_args_list[0].args[0]
    )

    # Profile ID must originate from authentication.
    assert USER_ID in (
        insert_statement.compile().params.values()
    )


@pytest.mark.asyncio
async def test_duplicate_profile_returns_409(
    test_app: FastAPI,
) -> None:
    """
    A duplicate profile creation must return 409.

    PostgreSQL ON CONFLICT DO NOTHING is modeled
    by returning no inserted identifier.
    """

    session = authenticated_session(test_app)

    session.execute.return_value = make_result(
        None
    )

    response = await send_request(
        test_app,
        "POST",
        API_PATH,
        json={
            "display_name": "Chess Player"
        },
    )

    assert response.status_code == 409

    assert response.json()["detail"] == (
        "Player profile already exists."
    )

    session.rollback.assert_awaited_once()

    session.commit.assert_not_awaited()


# ============================================================
# Profile Updates
# ============================================================

@pytest.mark.asyncio
async def test_update_display_name_only(
    test_app: FastAPI,
) -> None:
    """
    PATCH must change only explicitly supplied fields.
    """

    session = authenticated_session(test_app)

    profile = make_profile()

    session.execute.return_value = make_result(
        profile
    )

    response = await send_request(
        test_app,
        "PATCH",
        API_PATH,
        json={
            "display_name": "  Updated   Player  "
        },
    )

    assert response.status_code == 200

    assert response.json()["display_name"] == (
        "Updated Player"
    )

    # Unspecified fields must remain unchanged.
    assert response.json()["chesscom_username"] == (
        "test_player"
    )

    session.commit.assert_awaited_once()

    session.refresh.assert_awaited_once_with(
        profile
    )


@pytest.mark.asyncio
async def test_update_training_preferences(
    test_app: FastAPI,
) -> None:
    """Training preferences are validated and stored."""

    session = authenticated_session(test_app)

    profile = make_profile()

    session.execute.return_value = make_result(
        profile
    )

    response = await send_request(
        test_app,
        "PATCH",
        API_PATH,
        json={
            "training_preferences": {
                "difficulty": "advanced",
                "daily_puzzle_goal": 20,
            }
        },
    )

    assert response.status_code == 200

    preferences = response.json()[
        "training_preferences"
    ]

    assert preferences["difficulty"] == "advanced"

    assert preferences["daily_puzzle_goal"] == 20

    assert preferences["training_focus"] == "balanced"

    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_empty_update_does_not_commit(
    test_app: FastAPI,
) -> None:
    """An empty PATCH must not write to the database."""

    session = authenticated_session(test_app)

    session.execute.return_value = make_result(
        make_profile()
    )

    response = await send_request(
        test_app,
        "PATCH",
        API_PATH,
        json={},
    )

    assert response.status_code == 200

    session.commit.assert_not_awaited()


# ============================================================
# Input Validation
# ============================================================

@pytest.mark.asyncio
async def test_client_cannot_change_profile_id(
    test_app: FastAPI,
) -> None:
    """
    Client input cannot overwrite authenticated identity.
    """

    session = authenticated_session(test_app)

    response = await send_request(
        test_app,
        "PATCH",
        API_PATH,
        json={
            "id": str(uuid4())
        },
    )

    assert response.status_code == 422

    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_chesscom_username(
    test_app: FastAPI,
) -> None:
    """Invalid username formats must be rejected."""

    session = authenticated_session(test_app)

    response = await send_request(
        test_app,
        "POST",
        API_PATH,
        json={
            "chesscom_username": "not valid!"
        },
    )

    assert response.status_code == 422

    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_null_training_preferences_rejected(
    test_app: FastAPI,
) -> None:
    """Training preference updates cannot be null."""

    session = authenticated_session(test_app)

    response = await send_request(
        test_app,
        "PATCH",
        API_PATH,
        json={
            "training_preferences": None
        },
    )

    assert response.status_code == 422

    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_puzzle_goal_rejected(
    test_app: FastAPI,
) -> None:
    """Puzzle goals outside the allowed range fail."""

    session = authenticated_session(test_app)

    response = await send_request(
        test_app,
        "POST",
        API_PATH,
        json={
            "training_preferences": {
                "daily_puzzle_goal": 1000
            }
        },
    )

    assert response.status_code == 422

    session.execute.assert_not_awaited()


# ============================================================
# End of Player Profile Integration Tests
# ============================================================
