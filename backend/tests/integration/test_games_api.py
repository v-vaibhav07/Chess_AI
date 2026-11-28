
"""
ChessDNA AI — Chess Game API Integration Tests
==============================================

Tests:
- API route registration
- Anonymous request rejection
- Single and multiple PGN imports
- Duplicate detection
- Missing player profiles
- Invalid PGN and file encoding
- Upload size limits
- Unsupported media types
- Transaction failures and rollback
- Paginated game history
- Owner-scoped SQL queries
- Individual game retrieval
- Missing and foreign game responses
- Database failure handling

No live Supabase records are modified.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from fastapi import FastAPI
from httpx import (
    ASGITransport,
    AsyncClient,
    Response,
)

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.core.config import Settings
from app.core.security import AuthenticatedUser
from app.db.models import ChessGame
from app.db.session import get_db_session
from app.main import create_app


# ============================================================
# Constants
# ============================================================

USER_ID = UUID(
    "11111111-1111-4111-8111-111111111111"
)

OTHER_USER_ID = UUID(
    "22222222-2222-4222-8222-222222222222"
)

GAME_ID = UUID(
    "33333333-3333-4333-8333-333333333333"
)

SECOND_GAME_ID = UUID(
    "44444444-4444-4444-8444-444444444444"
)

GAMES_PATH = "/api/v1/games"

IMPORT_PATH = f"{GAMES_PATH}/import/pgn"

NOW = datetime(
    2026,
    1,
    1,
    tzinfo=timezone.utc,
)

PGN_HEADERS = {
    "Content-Type": "application/x-chess-pgn",
}

SAMPLE_PGN = """
[Event "Test Game"]
[Date "2026.11.23"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 1-0
"""

SECOND_PGN = """
[Event "Another Game"]
[Date "2026.11.22"]
[White "Carol"]
[Black "Daniel"]
[Result "1/2-1/2"]

1. d4 d5 2. c4 e6 1/2-1/2
"""

INVALID_PGN = """
[Event "Invalid Game"]
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Kxh8 *
"""


# ============================================================
# Application Fixture
# ============================================================

@pytest.fixture
def test_app() -> FastAPI:
    """
    Build a test application without production settings.

    Its database connection will never be initialized.
    """

    settings = Settings(
        _env_file=None,
        environment="test",
        debug=False,
        database_url=None,
        supabase_url=None,
        cors_origins="http://localhost:5173",
        log_level="WARNING",
    )

    return create_app(settings)


# ============================================================
# Test Helpers
# ============================================================

def make_result(
    value: Any = None,
    *,
    count: int | None = None,
    rows: list[Any] | None = None,
) -> MagicMock:
    """
    Build a mocked SQLAlchemy execution result.

    Supports:
    - scalar_one_or_none()
    - scalar_one()
    - scalars().all()
    """

    result = MagicMock()

    result.scalar_one_or_none.return_value = value

    if count is not None:
        result.scalar_one.return_value = count

    if rows is not None:
        result.scalars.return_value.all.return_value = (
            rows
        )

    return result


def make_game(
    *,
    game_id: UUID = GAME_ID,
    owner_id: UUID = USER_ID,
    white_player: str = "Alice",
    black_player: str = "Bob",
    result: str = "1-0",
) -> ChessGame:
    """
    Construct one unsaved SQLAlchemy game model.
    """

    return ChessGame(
        id=game_id,
        owner_id=owner_id,
        source="pgn_upload",
        pgn_text=SAMPLE_PGN.strip(),
        pgn_sha256="a" * 64,
        white_player=white_player,
        black_player=black_player,
        result=result,
        played_on=date(2026, 11, 23),
        opening_eco="C20",
        time_control="600+0",
        pgn_headers={
            "White": white_player,
            "Black": black_player,
            "Result": result,
        },
        analysis_status="pending",
        created_at=NOW,
        updated_at=NOW,
    )


def attach_authenticated_session(
    application: FastAPI,
) -> AsyncMock:
    """
    Override authentication and PostgreSQL dependencies.

    The authenticated UUID is controlled by the test,
    not by an HTTP request field.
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

    async def override_current_user():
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
    Send an HTTP request through FastAPI in memory.

    No Uvicorn server or external network is needed.
    """

    transport = ASGITransport(
        app=application,
        raise_app_exceptions=False,
    )

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.request(
            method,
            path,
            **kwargs,
        )


async def upload_pgn(
    application: FastAPI,
    content: bytes | str = SAMPLE_PGN,
    *,
    headers: dict[str, str] | None = None,
) -> Response:
    """Upload PGN data using the actual HTTP route."""

    if isinstance(content, str):
        content = content.encode("utf-8")

    return await send_request(
        application,
        "POST",
        IMPORT_PATH,
        content=content,
        headers=(
            PGN_HEADERS
            if headers is None
            else headers
        ),
    )


def assert_scoped_to_user(
    statement: Any,
) -> None:
    """
    Ensure a compiled query contains the verified UUID.

    This complements real database authorization tests,
    which must still be run separately.
    """

    parameters = statement.compile().params

    assert USER_ID in parameters.values()

    assert OTHER_USER_ID not in parameters.values()


# ============================================================
# Route Registration
# ============================================================

@pytest.mark.asyncio
async def test_game_routes_are_registered(
    test_app: FastAPI,
) -> None:
    """Verify all game endpoints appear in OpenAPI."""

    response = await send_request(
        test_app,
        "GET",
        "/openapi.json",
    )

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert IMPORT_PATH in paths
    assert GAMES_PATH in paths
    assert f"{GAMES_PATH}/{{game_id}}" in paths

    assert "post" in paths[IMPORT_PATH]
    assert "get" in paths[GAMES_PATH]
    assert "get" in paths[
        f"{GAMES_PATH}/{{game_id}}"
    ]

    for path, method in (
        (IMPORT_PATH, "post"),
        (GAMES_PATH, "get"),
        (f"{GAMES_PATH}/{{game_id}}", "get"),
    ):
        assert paths[path][method].get("security")


# ============================================================
# Authentication Tests
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", IMPORT_PATH),
        ("GET", GAMES_PATH),
        ("GET", f"{GAMES_PATH}/{GAME_ID}"),
    ],
)
async def test_anonymous_requests_return_401(
    test_app: FastAPI,
    method: str,
    path: str,
) -> None:
    """Private game endpoints require authentication."""

    kwargs: dict[str, Any] = {}

    if method == "POST":
        kwargs["content"] = SAMPLE_PGN.encode()
        kwargs["headers"] = PGN_HEADERS

    response = await send_request(
        test_app,
        method,
        path,
        **kwargs,
    )

    assert response.status_code == 401
    assert (
        response.headers["www-authenticate"]
        == "Bearer"
    )


# ============================================================
# Successful PGN Imports
# ============================================================

@pytest.mark.asyncio
async def test_import_single_game(
    test_app: FastAPI,
) -> None:
    """Valid PGN is parsed and inserted for its owner."""

    session = attach_authenticated_session(
        test_app
    )

    # 1. Profile lookup
    # 2. INSERT ... RETURNING game ID
    session.execute.side_effect = [
        make_result(USER_ID),
        make_result(GAME_ID),
    ]

    response = await upload_pgn(test_app)

    assert response.status_code == 200

    body = response.json()

    assert body["total_games"] == 1
    assert body["imported_count"] == 1
    assert body["duplicate_count"] == 0

    item = body["games"][0]

    assert item["game_number"] == 1
    assert item["game_id"] == str(GAME_ID)
    assert item["status"] == "imported"
    assert len(item["pgn_sha256"]) == 64

    assert session.execute.await_count == 2
    session.commit.assert_awaited_once()

    # Both the profile lookup and INSERT must use
    # the verified identity.
    for call in session.execute.await_args_list:
        assert_scoped_to_user(
            call.args[0]
        )


@pytest.mark.asyncio
async def test_duplicate_import_returns_existing_id(
    test_app: FastAPI,
) -> None:
    """
    Duplicate games are reported, not inserted twice.
    """

    session = attach_authenticated_session(
        test_app
    )

    session.execute.side_effect = [
        make_result(USER_ID),
        make_result(None),
        make_result(GAME_ID),
    ]

    response = await upload_pgn(test_app)

    assert response.status_code == 200

    body = response.json()

    assert body["imported_count"] == 0
    assert body["duplicate_count"] == 1

    assert body["games"][0]["status"] == (
        "duplicate"
    )

    assert body["games"][0]["game_id"] == (
        str(GAME_ID)
    )

    assert session.execute.await_count == 3

    for call in session.execute.await_args_list:
        assert_scoped_to_user(
            call.args[0]
        )

    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_import_multiple_games_one_commit(
    test_app: FastAPI,
) -> None:
    """Multi-game imports use one transaction commit."""

    session = attach_authenticated_session(
        test_app
    )

    session.execute.side_effect = [
        make_result(USER_ID),
        make_result(GAME_ID),
        make_result(SECOND_GAME_ID),
    ]

    response = await upload_pgn(
        test_app,
        SAMPLE_PGN + "\n\n" + SECOND_PGN,
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total_games"] == 2
    assert body["imported_count"] == 2
    assert body["duplicate_count"] == 0

    assert [
        game["game_number"]
        for game in body["games"]
    ] == [1, 2]

    session.commit.assert_awaited_once()


# ============================================================
# Profile Prerequisite
# ============================================================

@pytest.mark.asyncio
async def test_import_without_profile_returns_409(
    test_app: FastAPI,
) -> None:
    """Users must create a profile before importing."""

    session = attach_authenticated_session(
        test_app
    )

    session.execute.return_value = make_result(
        None
    )

    response = await upload_pgn(test_app)

    assert response.status_code == 409

    assert "Create your player profile" in (
        response.json()["detail"]
    )

    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


# ============================================================
# Invalid PGN and Upload Requests
# ============================================================

@pytest.mark.asyncio
async def test_invalid_chess_moves_return_422(
    test_app: FastAPI,
) -> None:
    """Illegal chess moves must reject the whole upload."""

    session = attach_authenticated_session(
        test_app
    )

    response = await upload_pgn(
        test_app,
        INVALID_PGN,
    )

    assert response.status_code == 422
    session.execute.assert_not_awaited()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_utf8_returns_422(
    test_app: FastAPI,
) -> None:
    """Invalid encoding must be rejected before storage."""

    session = attach_authenticated_session(
        test_app
    )

    response = await upload_pgn(
        test_app,
        b"\xff\xfe",
    )

    assert response.status_code == 422
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_unsupported_content_type_returns_415(
    test_app: FastAPI,
) -> None:
    """Only supported PGN media types are accepted."""

    session = attach_authenticated_session(
        test_app
    )

    response = await upload_pgn(
        test_app,
        SAMPLE_PGN,
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 415
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_upload_returns_422(
    test_app: FastAPI,
) -> None:
    """Empty PGN uploads must be rejected."""

    session = attach_authenticated_session(
        test_app
    )

    response = await upload_pgn(
        test_app,
        b"",
    )

    assert response.status_code == 422
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_oversized_upload_returns_413(
    test_app: FastAPI,
) -> None:
    """Enforce the 2 MB upload limit."""

    session = attach_authenticated_session(
        test_app
    )

    response = await upload_pgn(
        test_app,
        b"x" * 2_000_001,
    )

    assert response.status_code == 413
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_game_rejects_entire_batch(
    test_app: FastAPI,
) -> None:
    """No games are stored if one PGN game is invalid."""

    session = attach_authenticated_session(
        test_app
    )

    response = await upload_pgn(
        test_app,
        SAMPLE_PGN + "\n\n" + INVALID_PGN,
    )

    assert response.status_code == 422
    session.execute.assert_not_awaited()
    session.commit.assert_not_awaited()


# ============================================================
# Import Transaction Failures
# ============================================================

@pytest.mark.asyncio
async def test_import_database_failure_rolls_back(
    test_app: FastAPI,
) -> None:
    """Database errors must not leak SQL details."""

    session = attach_authenticated_session(
        test_app
    )

    session.execute.side_effect = SQLAlchemyError(
        "private database error details"
    )

    response = await upload_pgn(test_app)

    assert response.status_code == 503

    assert "private database" not in (
        response.text
    )

    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_unresolved_duplicate_rolls_back(
    test_app: FastAPI,
) -> None:
    """An inconsistent duplicate lookup aborts import."""

    session = attach_authenticated_session(
        test_app
    )

    session.execute.side_effect = [
        make_result(USER_ID),
        make_result(None),
        make_result(None),
    ]

    response = await upload_pgn(test_app)

    assert response.status_code == 503

    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


# ============================================================
# Game History
# ============================================================

@pytest.mark.asyncio
async def test_empty_game_history(
    test_app: FastAPI,
) -> None:
    """New users should receive an empty game list."""

    session = attach_authenticated_session(
        test_app
    )

    session.execute.side_effect = [
        make_result(count=0),
        make_result(rows=[]),
    ]

    response = await send_request(
        test_app,
        "GET",
        GAMES_PATH,
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total"] == 0
    assert body["games"] == []
    assert body["has_more"] is False
    assert body["limit"] == 20
    assert body["offset"] == 0

    session.execute.assert_awaited()


@pytest.mark.asyncio
async def test_paginated_game_history(
    test_app: FastAPI,
) -> None:
    """History is returned with pagination metadata."""

    session = attach_authenticated_session(
        test_app
    )

    first = make_game()

    second = make_game(
        game_id=SECOND_GAME_ID,
        white_player="Carol",
        black_player="Daniel",
        result="1/2-1/2",
    )

    session.execute.side_effect = [
        make_result(count=3),
        make_result(rows=[first, second]),
    ]

    response = await send_request(
        test_app,
        "GET",
        f"{GAMES_PATH}?limit=2&offset=0",
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total"] == 3
    assert body["limit"] == 2
    assert body["offset"] == 0
    assert body["has_more"] is True

    assert len(body["games"]) == 2

    assert body["games"][0]["id"] == str(GAME_ID)

    assert body["games"][1]["id"] == (
        str(SECOND_GAME_ID)
    )

    # Verify owner filtering on both SQL queries.
    assert session.execute.await_count == 2

    for call in session.execute.await_args_list:
        assert_scoped_to_user(
            call.args[0]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query_string",
    [
        "?limit=0",
        "?limit=101",
        "?offset=-1",
    ],
)
async def test_invalid_pagination_returns_422(
    test_app: FastAPI,
    query_string: str,
) -> None:
    """Reject pagination values outside valid ranges."""

    session = attach_authenticated_session(
        test_app
    )

    response = await send_request(
        test_app,
        "GET",
        GAMES_PATH + query_string,
    )

    assert response.status_code == 422
    session.execute.assert_not_awaited()


# ============================================================
# Game Details
# ============================================================

@pytest.mark.asyncio
async def test_get_game_details(
    test_app: FastAPI,
) -> None:
    """Return details of a game owned by the user."""

    session = attach_authenticated_session(
        test_app
    )

    session.execute.return_value = make_result(
        make_game()
    )

    response = await send_request(
        test_app,
        "GET",
        f"{GAMES_PATH}/{GAME_ID}",
    )

    assert response.status_code == 200

    body = response.json()

    assert body["id"] == str(GAME_ID)
    assert body["white_player"] == "Alice"
    assert body["black_player"] == "Bob"
    assert body["analysis_status"] == "pending"
    assert body["source"] == "pgn_upload"
    assert len(body["pgn_sha256"]) == 64
    assert "pgn_text" in body

    statement = (
        session.execute.await_args.args[0]
    )

    assert_scoped_to_user(statement)

    assert GAME_ID in (
        statement.compile().params.values()
    )


@pytest.mark.asyncio
async def test_missing_or_foreign_game_returns_404(
    test_app: FastAPI,
) -> None:
    """
    An inaccessible game is indistinguishable
    from a nonexistent game.
    """

    session = attach_authenticated_session(
        test_app
    )

    session.execute.return_value = make_result(
        None
    )

    response = await send_request(
        test_app,
        "GET",
        f"{GAMES_PATH}/{GAME_ID}",
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Chess game not found."
    )

    assert_scoped_to_user(
        session.execute.await_args.args[0]
    )


@pytest.mark.asyncio
async def test_invalid_game_id_returns_422(
    test_app: FastAPI,
) -> None:
    """Game IDs must be valid UUIDs."""

    session = attach_authenticated_session(
        test_app
    )

    response = await send_request(
        test_app,
        "GET",
        f"{GAMES_PATH}/not-a-valid-uuid",
    )

    assert response.status_code == 422
    session.execute.assert_not_awaited()


# ============================================================
# Database Failure Handling
# ============================================================

@pytest.mark.asyncio
async def test_history_database_error_returns_503(
    test_app: FastAPI,
) -> None:
    """Game history failures return sanitized errors."""

    session = attach_authenticated_session(
        test_app
    )

    session.execute.side_effect = SQLAlchemyError(
        "private SQL query details"
    )

    response = await send_request(
        test_app,
        "GET",
        GAMES_PATH,
    )

    assert response.status_code == 503

    assert "private SQL" not in response.text


@pytest.mark.asyncio
async def test_detail_database_error_returns_503(
    test_app: FastAPI,
) -> None:
    """Game detail failures return sanitized errors."""

    session = attach_authenticated_session(
        test_app
    )

    session.execute.side_effect = SQLAlchemyError(
        "private SQL query details"
    )

    response = await send_request(
        test_app,
        "GET",
        f"{GAMES_PATH}/{GAME_ID}",
    )

    assert response.status_code == 503

    assert "private SQL" not in response.text


# ============================================================
# End of Game API Integration Tests
# ============================================================
