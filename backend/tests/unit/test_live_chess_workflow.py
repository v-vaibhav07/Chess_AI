"""Isolated tests for the optional live PGN and Stockfish verification client.

All HTTP calls use httpx.MockTransport. No Supabase account, real server,
Stockfish process or database connection is required.
"""

from __future__ import annotations

from uuid import UUID

import httpx
import pytest

from scripts.live_chess_workflow import (
    BASE_URL,
    PLAYER_NAME,
    SAMPLE_PGN,
    LiveWorkflowError,
    check_database_ready,
    check_player_profile,
    confirmed,
    execute_workflow,
    request_json,
)
from app.services.pgn_parser import parse_pgn


USER_ID = UUID("11111111-1111-4111-8111-111111111111")
GAME_ID = UUID("22222222-2222-4222-8222-222222222222")
FINGERPRINT_ID = UUID("33333333-3333-4333-8333-333333333333")
ACCESS_TOKEN = "fake-private-test-token"
PARSED_GAME = parse_pgn(SAMPLE_PGN)[0]


class FakeLocalAPI:
    """Deterministic representation of the API's expected response contract."""

    def __init__(
        self,
        *,
        duplicate: bool = False,
        bad_hash: bool = False,
        bad_profile: bool = False,
        empty_analysis: bool = False,
        fail_analysis: bool = False,
    ) -> None:
        self.duplicate = duplicate
        self.bad_hash = bad_hash
        self.bad_profile = bad_profile
        self.empty_analysis = empty_analysis
        self.fail_analysis = fail_analysis
        self.completed = False
        self.calls: list[tuple[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        self.calls.append((method, path))

        if path == "/api/v1/health/ready" and method == "GET":
            return httpx.Response(200, json={"status": "ready", "database": "connected"})

        assert request.headers.get("Authorization") == f"Bearer {ACCESS_TOKEN}"

        if path == "/api/v1/players/me" and method == "GET":
            user_id = UUID("44444444-4444-4444-8444-444444444444") if self.bad_profile else USER_ID
            return httpx.Response(200, json={"id": str(user_id)})

        if path == "/api/v1/games/import/pgn" and method == "POST":
            assert request.content == SAMPLE_PGN.encode("utf-8")
            assert request.headers["content-type"] == "application/x-chess-pgn"
            status = "duplicate" if self.duplicate else "imported"
            fingerprint = "0" * 64 if self.bad_hash else PARSED_GAME.pgn_sha256
            return httpx.Response(200, json={
                "total_games": 1,
                "imported_count": int(not self.duplicate),
                "duplicate_count": int(self.duplicate),
                "games": [{
                    "game_number": 1,
                    "game_id": str(GAME_ID),
                    "status": status,
                    "pgn_sha256": fingerprint,
                }],
            })

        if path == f"/api/v1/games/{GAME_ID}" and method == "GET":
            return httpx.Response(200, json={
                "id": str(GAME_ID),
                "pgn_sha256": PARSED_GAME.pgn_sha256,
                "analysis_status": "completed" if self.completed else "pending",
            })

        if path == "/api/v1/analysis/run" and method == "POST":
            assert request.content
            import json
            data = json.loads(request.content)
            assert data == {"game_ids": [str(GAME_ID)], "player_name": PLAYER_NAME}
            if self.fail_analysis:
                return httpx.Response(503, json={"detail": "Stockfish analysis is unavailable."})
            self.completed = True
            return httpx.Response(200, json={
                "saved_game_count": 1,
                "analyzed_plies": PARSED_GAME.ply_count,
                "positions_evaluated": PARSED_GAME.ply_count + 1,
                "fingerprint_id": str(FINGERPRINT_ID),
                "fingerprint_status": "insufficient_data",
                "schema_version": "chessdna.analysis.v1",
            })

        if path == f"/api/v1/analysis/games/{GAME_ID}" and method == "GET":
            return httpx.Response(200, json={
                "game_id": str(GAME_ID),
                "status": "completed",
                "player_color": "white",
                "moves_analyzed": PARSED_GAME.ply_count,
                "positions_evaluated": PARSED_GAME.ply_count + 1,
                "analysis_payload": {
                    "moves": [] if self.empty_analysis else [
                        {"ply": i + 1} for i in range(PARSED_GAME.ply_count)
                    ]
                },
            })

        if path == "/api/v1/analysis/fingerprint" and method == "GET":
            assert request.url.params["player_name"] == PLAYER_NAME
            return httpx.Response(200, json={
                "id": str(FINGERPRINT_ID),
                "player_name": PLAYER_NAME.casefold(),
                "schema_version": "chessdna.analysis.v1",
                "analyzed_games": 1,
                "fingerprint_payload": {
                    "decision_fingerprint": {"status": "insufficient_data"}
                },
            })

        raise AssertionError(f"Unexpected API request: {method} {path}")


@pytest.mark.asyncio
async def test_read_only_preflight_performs_no_writes() -> None:
    api = FakeLocalAPI()
    async with httpx.AsyncClient(
        base_url=BASE_URL, transport=httpx.MockTransport(api)
    ) as client:
        await check_database_ready(client)
        await check_player_profile(client, ACCESS_TOKEN, USER_ID)

    assert api.calls == [
        ("GET", "/api/v1/health/ready"),
        ("GET", "/api/v1/players/me"),
    ]


@pytest.mark.asyncio
async def test_complete_live_workflow_contract() -> None:
    api = FakeLocalAPI()
    async with httpx.AsyncClient(
        base_url=BASE_URL, transport=httpx.MockTransport(api)
    ) as client:
        result = await execute_workflow(client, ACCESS_TOKEN)

    assert result.game_id == GAME_ID
    assert result.import_status == "imported"
    assert result.moves_analyzed == 4
    assert result.positions_evaluated == 5
    assert result.fingerprint_status == "insufficient_data"
    assert ("POST", "/api/v1/games/import/pgn") in api.calls
    assert ("POST", "/api/v1/analysis/run") in api.calls
    assert api.completed is True


@pytest.mark.asyncio
async def test_existing_game_is_handled_safely() -> None:
    api = FakeLocalAPI(duplicate=True)
    async with httpx.AsyncClient(
        base_url=BASE_URL, transport=httpx.MockTransport(api)
    ) as client:
        result = await execute_workflow(client, ACCESS_TOKEN)
    assert result.import_status == "duplicate"
    assert result.game_id == GAME_ID


@pytest.mark.asyncio
async def test_wrong_profile_identity_is_rejected() -> None:
    api = FakeLocalAPI(bad_profile=True)
    async with httpx.AsyncClient(
        base_url=BASE_URL, transport=httpx.MockTransport(api)
    ) as client:
        with pytest.raises(LiveWorkflowError, match="does not match"):
            await check_player_profile(client, ACCESS_TOKEN, USER_ID)

    assert not any(method == "POST" for method, _ in api.calls)


@pytest.mark.asyncio
async def test_import_fingerprint_mismatch_stops_analysis() -> None:
    api = FakeLocalAPI(bad_hash=True)
    async with httpx.AsyncClient(
        base_url=BASE_URL, transport=httpx.MockTransport(api)
    ) as client:
        with pytest.raises(LiveWorkflowError, match="fingerprint differs"):
            await execute_workflow(client, ACCESS_TOKEN)
    assert ("POST", "/api/v1/analysis/run") not in api.calls


@pytest.mark.asyncio
async def test_incomplete_stored_analysis_is_rejected() -> None:
    api = FakeLocalAPI(empty_analysis=True)
    async with httpx.AsyncClient(
        base_url=BASE_URL, transport=httpx.MockTransport(api)
    ) as client:
        with pytest.raises(LiveWorkflowError, match="incomplete"):
            await execute_workflow(client, ACCESS_TOKEN)


@pytest.mark.asyncio
async def test_engine_failure_explained_without_exposing_token() -> None:
    api = FakeLocalAPI(fail_analysis=True)
    async with httpx.AsyncClient(
        base_url=BASE_URL, transport=httpx.MockTransport(api)
    ) as client:
        with pytest.raises(LiveWorkflowError, match="HTTP 503") as error:
            await execute_workflow(client, ACCESS_TOKEN)
    assert ACCESS_TOKEN not in str(error.value)


@pytest.mark.asyncio
async def test_unauthorized_response_does_not_expose_token() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(401, json={"detail": "Unauthorized"})
    )
    async with httpx.AsyncClient(base_url=BASE_URL, transport=transport) as client:
        with pytest.raises(LiveWorkflowError, match="HTTP 401") as error:
            await request_json(
                client, "GET", "/api/v1/players/me", access_token=ACCESS_TOKEN
            )
    assert ACCESS_TOKEN not in str(error.value)


def test_confirmation_requires_exact_run() -> None:
    assert confirmed("RUN")
    assert not confirmed("run")
    assert not confirmed("yes")
    assert not confirmed("")


def test_sample_pgn_is_single_legal_four_ply_game() -> None:
    games = parse_pgn(SAMPLE_PGN)
    assert len(games) == 1
    assert games[0].white_player == PLAYER_NAME
    assert games[0].ply_count == 4
    assert len(games[0].pgn_sha256) == 64
