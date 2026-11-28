
"""
ChessDNA AI — Analysis API Integration Tests
============================================

HTTP-level tests using FastAPI and httpx.

Covers:
- Route registration and OpenAPI security
- Anonymous request rejection
- Analysis request validation
- Owner-scoped game lookups
- Successful analysis and persistence response
- Missing and inaccessible games
- Engine and database failures
- Saved game analysis retrieval
- Decision Fingerprint retrieval

Authentication, SQL execution and Stockfish are
replaced with controlled test dependencies.

No real Supabase writes or engine processes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import chess
import pytest

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.api.v1.endpoints import analysis as analysis_api
from app.core.config import Settings
from app.core.security import AuthenticatedUser
from app.db.session import get_db_session
from app.main import create_app

from app.services.analysis_pipeline import (
    AnalysisBudgetError,
    AnalysisPipelineError,
    ChessAnalysisPipeline,
    PlayerIdentificationError,
    SCHEMA_VERSION,
)
from app.services.analysis_persistence import (
    AnalysisOwnershipError,
    AnalysisPayloadError,
    AnalysisPersistenceResult,
    AnalysisStorageUnavailable,
    SavedGameAnalysis,
)
from app.services.chess_engine import (
    PositionEvaluation,
    StockfishUnavailable,
)
from app.services.pgn_parser import (
    PGNValidationError,
    parse_pgn,
)


USER_ID = UUID(
    "11111111-1111-4111-8111-111111111111"
)

GAME_ID = UUID(
    "33333333-3333-4333-8333-333333333333"
)

ANALYSIS_ID = UUID(
    "44444444-4444-4444-8444-444444444444"
)

FINGERPRINT_ID = UUID(
    "55555555-5555-4555-8555-555555555555"
)

NOW = datetime(
    2026, 11, 24, tzinfo=timezone.utc
)

BASE = "/api/v1/analysis"

SAMPLE_PGN = """
[Event "Analysis API Test"]
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""

PARSED_GAME = parse_pgn(SAMPLE_PGN)[0]


# ============================================================
# Test Application
# ============================================================

@pytest.fixture
def test_app() -> FastAPI:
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


def attach_auth(
    application: FastAPI,
) -> AsyncMock:
    """Provide a verified test identity and fake session."""

    session = AsyncMock(spec=AsyncSession)

    user = AuthenticatedUser(
        id=USER_ID,
        role="authenticated",
        audience="authenticated",
        issuer=(
            "https://test-project.supabase.co/auth/v1"
        ),
    )

    async def override_user():
        return user

    async def override_session():
        yield session

    application.dependency_overrides[
        get_current_user
    ] = override_user

    application.dependency_overrides[
        get_db_session
    ] = override_session

    return session


async def request(
    application: FastAPI,
    method: str,
    path: str,
    **kwargs,
):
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


def fake_result(
    *,
    rows=None,
    scalar=None,
):
    result = MagicMock()

    result.scalars.return_value.all.return_value = (
        rows if rows is not None else []
    )

    result.scalar_one_or_none.return_value = scalar

    return result


def stored_game():
    return SimpleNamespace(
        id=GAME_ID,
        owner_id=USER_ID,
        pgn_text=PARSED_GAME.pgn_text,
        pgn_sha256=PARSED_GAME.pgn_sha256,
    )


def run_body():
    return {
        "game_ids": [str(GAME_ID)],
        "player_name": "Alice",
    }


def assert_owner_scoped(statement) -> None:
    params = statement.compile().params

    assert USER_ID in params.values()


# ============================================================
# Fake Analytical Engine
# ============================================================

class ZeroScoreEngine:
    """Produces valid, deterministic position evaluations."""

    def analyze_position(
        self,
        board: chess.Board,
        *,
        perspective,
    ) -> PositionEvaluation:
        assert perspective == chess.WHITE

        return PositionEvaluation(
            fen=board.fen(),
            perspective="white",
            centipawns=0,
            mate_in=None,
            mate_winner=None,
            best_move_uci=None,
            principal_variation_uci=(),
            depth=10,
            terminal=False,
        )


def pipeline_result():
    pipeline = ChessAnalysisPipeline(
        ZeroScoreEngine()
    )

    return pipeline.analyze_games(
        [PARSED_GAME],
        player_name="Alice",
    )


def saved_result() -> AnalysisPersistenceResult:
    return AnalysisPersistenceResult(
        owner_id=USER_ID,
        player_name="alice",
        schema_version=SCHEMA_VERSION,
        games=(
            SavedGameAnalysis(
                game_id=GAME_ID,
                analysis_id=ANALYSIS_ID,
                pgn_sha256=PARSED_GAME.pgn_sha256,
            ),
        ),
        fingerprint_id=FINGERPRINT_ID,
    )


def prepare_run(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Mock only the expensive engine worker and
    the final persistence function.

    HTTP routing and request validation remain real.
    """

    session = attach_auth(app)

    session.execute.return_value = fake_result(
        rows=[stored_game()]
    )

    result = pipeline_result()

    worker = AsyncMock(
        return_value=result
    )

    persistence = AsyncMock(
        return_value=saved_result()
    )

    monkeypatch.setattr(
        analysis_api,
        "run_in_threadpool",
        worker,
    )

    monkeypatch.setattr(
        analysis_api,
        "persist_analysis_result",
        persistence,
    )

    return session, worker, persistence


# ============================================================
# Route Registration
# ============================================================

@pytest.mark.asyncio
async def test_analysis_routes_registered(
    test_app: FastAPI,
):
    response = await request(
        test_app, "GET", "/openapi.json"
    )

    assert response.status_code == 200

    paths = response.json()["paths"]

    expected = (
        (f"{BASE}/run", "post"),
        (f"{BASE}/games/{{game_id}}", "get"),
        (f"{BASE}/fingerprint", "get"),
    )

    for path, method in expected:
        assert path in paths
        assert method in paths[path]
        assert paths[path][method].get("security")


# ============================================================
# Anonymous Access
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", f"{BASE}/run"),
        ("GET", f"{BASE}/games/{GAME_ID}"),
        ("GET", f"{BASE}/fingerprint?player_name=Alice"),
    ],
)
async def test_anonymous_access_rejected(
    test_app: FastAPI,
    method: str,
    path: str,
):
    kwargs = {}

    if method == "POST":
        kwargs["json"] = run_body()

    response = await request(
        test_app,
        method,
        path,
        **kwargs,
    )

    assert response.status_code == 401


# ============================================================
# Request Validation
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {
            "game_ids": [],
            "player_name": "Alice",
        },
        {
            "game_ids": [
                str(GAME_ID),
                str(GAME_ID),
            ],
            "player_name": "Alice",
        },
        {
            "game_ids": ["invalid-uuid"],
            "player_name": "Alice",
        },
        {
            "game_ids": [str(GAME_ID)],
            "player_name": "",
        },
        {
            "game_ids": [str(GAME_ID)],
            "player_name": "Alice",
            "owner_id": str(USER_ID),
        },
    ],
)
async def test_invalid_run_request_rejected(
    test_app: FastAPI,
    body: dict,
):
    session = attach_auth(test_app)

    response = await request(
        test_app,
        "POST",
        f"{BASE}/run",
        json=body,
    )

    assert response.status_code == 422
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_whitespace_player_name_rejected(
    test_app: FastAPI,
):
    session = attach_auth(test_app)

    response = await request(
        test_app,
        "POST",
        f"{BASE}/run",
        json={
            "game_ids": [str(GAME_ID)],
            "player_name": "   ",
        },
    )

    assert response.status_code == 422
    session.execute.assert_not_awaited()


# ============================================================
# Successful Analysis
# ============================================================

@pytest.mark.asyncio
async def test_successful_authenticated_analysis(
    test_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
):
    session, worker, persistence = prepare_run(
        test_app,
        monkeypatch,
    )

    response = await request(
        test_app,
        "POST",
        f"{BASE}/run",
        json=run_body(),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["saved_game_count"] == 1
    assert body["analyzed_plies"] == 4
    assert body["positions_evaluated"] == 5
    assert body["fingerprint_id"] == str(
        FINGERPRINT_ID
    )
    assert body["schema_version"] == SCHEMA_VERSION

    session.execute.assert_awaited_once()
    session.rollback.assert_awaited_once()

    statement = session.execute.await_args.args[0]
    assert_owner_scoped(statement)

    worker.assert_awaited_once()
    persistence.assert_awaited_once()

    assert (
        persistence.await_args.kwargs["owner_id"]
        == USER_ID
    )


@pytest.mark.asyncio
async def test_analysis_uses_saved_game_content(
    test_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
):
    _, worker, _ = prepare_run(
        test_app,
        monkeypatch,
    )

    response = await request(
        test_app,
        "POST",
        f"{BASE}/run",
        json=run_body(),
    )

    assert response.status_code == 200

    args = worker.await_args.args

    assert args[0] is analysis_api.run_stockfish_pipeline

    assert args[1] == [
        (
            PARSED_GAME.pgn_text,
            PARSED_GAME.pgn_sha256,
        )
    ]

    assert args[2] == "alice"


# ============================================================
# Ownership and Missing Games
# ============================================================

@pytest.mark.asyncio
async def test_missing_game_returns_404(
    test_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
):
    session, worker, persistence = prepare_run(
        test_app,
        monkeypatch,
    )

    session.execute.return_value = fake_result(
        rows=[]
    )

    response = await request(
        test_app,
        "POST",
        f"{BASE}/run",
        json=run_body(),
    )

    assert response.status_code == 404

    worker.assert_not_awaited()
    persistence.assert_not_awaited()

    assert_owner_scoped(
        session.execute.await_args.args[0]
    )


@pytest.mark.asyncio
async def test_game_lookup_database_failure(
    test_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
):
    session, worker, _ = prepare_run(
        test_app,
        monkeypatch,
    )

    session.execute.side_effect = SQLAlchemyError(
        "private SQL details"
    )

    response = await request(
        test_app,
        "POST",
        f"{BASE}/run",
        json=run_body(),
    )

    assert response.status_code == 503
    assert "private SQL" not in response.text

    worker.assert_not_awaited()
    session.rollback.assert_awaited_once()


# ============================================================
# Worker Failure Responses
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,expected_status",
    [
        (
            AnalysisBudgetError("Budget exceeded"),
            413,
        ),
        (
            PlayerIdentificationError("Player absent"),
            422,
        ),
        (
            PGNValidationError("Bad PGN"),
            409,
        ),
        (
            AnalysisPipelineError("Bad analysis"),
            409,
        ),
        (
            StockfishUnavailable("Engine unavailable"),
            503,
        ),
    ],
)
async def test_worker_failures_return_safe_errors(
    test_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_status: int,
):
    _, worker, persistence = prepare_run(
        test_app,
        monkeypatch,
    )

    worker.side_effect = error

    response = await request(
        test_app,
        "POST",
        f"{BASE}/run",
        json=run_body(),
    )

    assert response.status_code == expected_status

    persistence.assert_not_awaited()


# ============================================================
# Persistence Failure Responses
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,expected_status",
    [
        (
            AnalysisOwnershipError("Game unavailable"),
            404,
        ),
        (
            AnalysisPayloadError("Invalid result"),
            409,
        ),
        (
            AnalysisStorageUnavailable("Storage error"),
            503,
        ),
    ],
)
async def test_persistence_failures(
    test_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_status: int,
):
    _, _, persistence = prepare_run(
        test_app,
        monkeypatch,
    )

    persistence.side_effect = error

    response = await request(
        test_app,
        "POST",
        f"{BASE}/run",
        json=run_body(),
    )

    assert response.status_code == expected_status


# ============================================================
# Saved Game Analysis Retrieval
# ============================================================

def saved_analysis_record():
    return SimpleNamespace(
        id=ANALYSIS_ID,
        game_id=GAME_ID,
        owner_id=USER_ID,
        schema_version=SCHEMA_VERSION,
        status="completed",
        player_color="white",
        engine_name="Stockfish",
        engine_depth=10,
        moves_analyzed=4,
        positions_evaluated=5,
        analysis_payload={
            "schema_version": SCHEMA_VERSION,
            "moves": [],
        },
        created_at=NOW,
        updated_at=NOW,
    )


@pytest.mark.asyncio
async def test_get_saved_game_analysis(
    test_app: FastAPI,
):
    session = attach_auth(test_app)

    session.execute.return_value = fake_result(
        scalar=saved_analysis_record()
    )

    response = await request(
        test_app,
        "GET",
        f"{BASE}/games/{GAME_ID}",
    )

    assert response.status_code == 200

    body = response.json()

    assert body["game_id"] == str(GAME_ID)
    assert body["status"] == "completed"
    assert body["moves_analyzed"] == 4

    assert_owner_scoped(
        session.execute.await_args.args[0]
    )


@pytest.mark.asyncio
async def test_missing_game_analysis_returns_404(
    test_app: FastAPI,
):
    session = attach_auth(test_app)

    session.execute.return_value = fake_result(
        scalar=None
    )

    response = await request(
        test_app,
        "GET",
        f"{BASE}/games/{GAME_ID}",
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_game_analysis_database_error(
    test_app: FastAPI,
):
    session = attach_auth(test_app)

    session.execute.side_effect = SQLAlchemyError(
        "private data"
    )

    response = await request(
        test_app,
        "GET",
        f"{BASE}/games/{GAME_ID}",
    )

    assert response.status_code == 503
    assert "private data" not in response.text


# ============================================================
# Decision Fingerprint Retrieval
# ============================================================

def fingerprint_record():
    return SimpleNamespace(
        id=FINGERPRINT_ID,
        owner_id=USER_ID,
        player_name="alice",
        schema_version=SCHEMA_VERSION,
        analyzed_games=1,
        evaluated_opportunities=2,
        mistake_count=0,
        fingerprint_payload={
            "schema_version": SCHEMA_VERSION,
            "decision_fingerprint": {
                "status": "insufficient_data",
                "patterns": [],
            },
        },
        created_at=NOW,
        updated_at=NOW,
    )


@pytest.mark.asyncio
async def test_get_saved_fingerprint(
    test_app: FastAPI,
):
    session = attach_auth(test_app)

    session.execute.return_value = fake_result(
        scalar=fingerprint_record()
    )

    response = await request(
        test_app,
        "GET",
        f"{BASE}/fingerprint?player_name=ALICE",
    )

    assert response.status_code == 200

    body = response.json()

    assert body["player_name"] == "alice"
    assert body["analyzed_games"] == 1

    assert_owner_scoped(
        session.execute.await_args.args[0]
    )


@pytest.mark.asyncio
async def test_missing_fingerprint_returns_404(
    test_app: FastAPI,
):
    session = attach_auth(test_app)

    session.execute.return_value = fake_result(
        scalar=None
    )

    response = await request(
        test_app,
        "GET",
        f"{BASE}/fingerprint?player_name=Alice",
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_fingerprint_database_error(
    test_app: FastAPI,
):
    session = attach_auth(test_app)

    session.execute.side_effect = SQLAlchemyError(
        "private database details"
    )

    response = await request(
        test_app,
        "GET",
        f"{BASE}/fingerprint?player_name=Alice",
    )

    assert response.status_code == 503
    assert "private database" not in response.text
