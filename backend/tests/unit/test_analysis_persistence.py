
"""
ChessDNA AI — Analysis Persistence Tests
=========================================

Verify:
- Full analysis result persistence
- Multiple games in one transaction
- PostgreSQL conflict-safe upserts
- Owner-scoped queries and updates
- JSONB payload structure
- Versioned Decision Fingerprints
- Game analysis completion status
- Missing/foreign game rejection
- Atomic rollback on database failures
- Validation before database access

No production Supabase records are modified.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, NAMESPACE_DNS, uuid5

import chess
import pytest

from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.analysis_pipeline import (
    AnalysisPipelineResult,
    ChessAnalysisPipeline,
    SCHEMA_VERSION,
)
from app.services.analysis_persistence import (
    AnalysisOwnershipError,
    AnalysisPayloadError,
    AnalysisStorageUnavailable,
    persist_analysis_result,
)
from app.services.chess_engine import PositionEvaluation


# ============================================================
# Test IDs
# ============================================================

OWNER_ID = UUID(
    "11111111-1111-4111-8111-111111111111"
)

OTHER_OWNER_ID = UUID(
    "22222222-2222-4222-8222-222222222222"
)


# ============================================================
# Fake Chess Engine
# ============================================================

class FakeEngine:
    """Deterministic engine for preparing real reports."""

    def analyze_position(
        self,
        position: chess.Board,
        *,
        perspective: chess.Color,
    ) -> PositionEvaluation:
        if perspective != chess.WHITE:
            raise AssertionError(
                "Expected White-perspective evaluations."
            )

        return PositionEvaluation(
            fen=position.fen(),
            perspective="white",
            centipawns=0,
            mate_in=None,
            mate_winner=None,
            best_move_uci=None,
            principal_variation_uci=(),
            depth=10,
            terminal=False,
        )


# ============================================================
# Analysis Result Factory
# ============================================================

def build_pipeline_result(
    game_count: int = 1,
) -> AnalysisPipelineResult:
    """
    Prepare fully validated game analyses using
    actual PGN parsing and position extraction.
    """

    games = []

    for index in range(game_count):
        games.append(
            f'''
[Event "Persistence Test {index}"]
[White "Student"]
[Black "Opponent"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
'''
        )

    pgn = "\n\n".join(games)

    pipeline = ChessAnalysisPipeline(
        FakeEngine()
    )

    return pipeline.analyze_pgn(
        pgn,
        player_name="Student",
    )


# ============================================================
# Mock PostgreSQL Session
# ============================================================

def make_uuid(value: str) -> UUID:
    """Generate deterministic UUIDs for test records."""

    return uuid5(
        NAMESPACE_DNS,
        f"chessdna-persistence-test:{value}",
    )


def make_fake_db(
    result: AnalysisPipelineResult,
    *,
    matching_rows: list[
        tuple[UUID, str]
    ] | None = None,
    updated_ids: list[UUID] | None = None,
    fail_execute_at: int | None = None,
) -> tuple[
    AsyncMock,
    list[Any],
    list[tuple[UUID, str]],
    UUID,
]:
    """
    Simulate the expected PostgreSQL query sequence.

    Expected calls:
        1. SELECT owned games
        2..N+1. UPSERT game analyses
        N+2. UPSERT fingerprint
        N+3. UPDATE game statuses
    """

    session = AsyncMock(
        spec=AsyncSession
    )

    original_rows = [
        (
            make_uuid(game.parsed_game.pgn_sha256),
            game.parsed_game.pgn_sha256,
        )
        for game in result.games
    ]

    rows = (
        original_rows
        if matching_rows is None
        else matching_rows
    )

    fingerprint_id = make_uuid(
        "fingerprint"
    )

    statements: list[Any] = []

    game_count = len(result.games)

    async def execute_statement(statement):
        statements.append(statement)

        call_number = len(statements)

        if call_number == fail_execute_at:
            raise SQLAlchemyError(
                "private database error details"
            )

        response = MagicMock()

        if call_number == 1:
            response.all.return_value = rows

        elif 2 <= call_number <= game_count + 1:
            analysis_index = call_number - 2

            response.scalar_one.return_value = (
                make_uuid(
                    "analysis-"
                    + str(analysis_index)
                )
            )

        elif call_number == game_count + 2:
            response.scalar_one.return_value = (
                fingerprint_id
            )

        elif call_number == game_count + 3:
            response.scalars.return_value.all.return_value = (
                [row[0] for row in rows]
                if updated_ids is None
                else updated_ids
            )

        else:
            raise AssertionError(
                "Unexpected database query."
            )

        return response

    session.execute.side_effect = (
        execute_statement
    )

    return (
        session,
        statements,
        original_rows,
        fingerprint_id,
    )


# ============================================================
# SQL Inspection Helpers
# ============================================================

def compile_sql(statement) -> tuple[str, dict]:
    """Compile a query using PostgreSQL SQL syntax."""

    compiled = statement.compile(
        dialect=postgresql.dialect()
    )

    return (
        str(compiled).lower(),
        compiled.params,
    )


def assert_owner_scoped(statement) -> None:
    """Verify the owner UUID is bound to the SQL query."""

    _, parameters = compile_sql(statement)

    assert OWNER_ID in parameters.values()

    assert OTHER_OWNER_ID not in parameters.values()


# ============================================================
# Successful Persistence
# ============================================================

@pytest.mark.asyncio
async def test_persist_single_game() -> None:
    analysis = build_pipeline_result()

    (
        session,
        statements,
        rows,
        fingerprint_id,
    ) = make_fake_db(analysis)

    saved = await persist_analysis_result(
        session,
        owner_id=OWNER_ID,
        result=analysis,
    )

    assert saved.owner_id == OWNER_ID
    assert saved.player_name == "student"
    assert saved.schema_version == SCHEMA_VERSION

    assert saved.saved_game_count == 1
    assert saved.fingerprint_id == fingerprint_id

    assert saved.games[0].game_id == rows[0][0]
    assert saved.games[0].pgn_sha256 == rows[0][1]

    assert len(statements) == 4

    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_persist_multiple_games() -> None:
    analysis = build_pipeline_result(
        game_count=2
    )

    (
        session,
        statements,
        rows,
        _,
    ) = make_fake_db(analysis)

    saved = await persist_analysis_result(
        session,
        owner_id=OWNER_ID,
        result=analysis,
    )

    assert saved.saved_game_count == 2

    assert [
        item.game_id
        for item in saved.games
    ] == [
        row[0]
        for row in rows
    ]

    # SELECT + 2 game UPSERTs + fingerprint UPSERT
    # + status UPDATE = 5 SQL executions.
    assert len(statements) == 5

    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_every_query_is_owner_scoped() -> None:
    analysis = build_pipeline_result(
        game_count=2
    )

    session, statements, _, _ = make_fake_db(
        analysis
    )

    await persist_analysis_result(
        session,
        owner_id=OWNER_ID,
        result=analysis,
    )

    assert len(statements) == 5

    for statement in statements:
        assert_owner_scoped(statement)


@pytest.mark.asyncio
async def test_upserts_use_postgresql_conflicts() -> None:
    analysis = build_pipeline_result()

    session, statements, _, _ = make_fake_db(
        analysis
    )

    await persist_analysis_result(
        session,
        owner_id=OWNER_ID,
        result=analysis,
    )

    game_sql, _ = compile_sql(
        statements[1]
    )

    fingerprint_sql, _ = compile_sql(
        statements[2]
    )

    assert "insert into game_analyses" in game_sql

    assert "on conflict" in game_sql
    assert "do update" in game_sql

    assert (
        "insert into decision_fingerprints"
        in fingerprint_sql
    )

    assert "on conflict" in fingerprint_sql
    assert "do update" in fingerprint_sql


@pytest.mark.asyncio
async def test_completion_updates_only_owned_games() -> None:
    analysis = build_pipeline_result()

    session, statements, rows, _ = make_fake_db(
        analysis
    )

    await persist_analysis_result(
        session,
        owner_id=OWNER_ID,
        result=analysis,
    )

    sql, parameters = compile_sql(
        statements[-1]
    )

    assert "update chess_games" in sql

    assert "completed" in parameters.values()

    assert OWNER_ID in parameters.values()

    assert rows[0][0] in next(
        value
        for value in parameters.values()
        if isinstance(value, (list, tuple))
    )


@pytest.mark.asyncio
async def test_analysis_payload_contains_moves() -> None:
    analysis = build_pipeline_result()

    session, statements, _, _ = make_fake_db(
        analysis
    )

    await persist_analysis_result(
        session,
        owner_id=OWNER_ID,
        result=analysis,
    )

    _, parameters = compile_sql(
        statements[1]
    )

    payloads = [
        value
        for value in parameters.values()
        if isinstance(value, dict)
        and value.get("schema_version")
        == SCHEMA_VERSION
    ]

    assert len(payloads) == 1

    payload = payloads[0]

    assert payload["ply_count"] == 4
    assert len(payload["moves"]) == 4

    assert payload["player_color"] == "white"

    assert "position_features" in (
        payload["moves"][0]
    )

    assert "pgn_text" not in payload


@pytest.mark.asyncio
async def test_engine_metadata_is_saved() -> None:
    analysis = build_pipeline_result()

    session, statements, _, _ = make_fake_db(
        analysis
    )

    await persist_analysis_result(
        session,
        owner_id=OWNER_ID,
        result=analysis,
        engine_name="Stockfish",
    )

    _, parameters = compile_sql(
        statements[1]
    )

    assert "Stockfish" in parameters.values()
    assert 10 in parameters.values()


@pytest.mark.asyncio
async def test_fingerprint_contains_batch_summary() -> None:
    analysis = build_pipeline_result(
        game_count=2
    )

    session, statements, _, _ = make_fake_db(
        analysis
    )

    await persist_analysis_result(
        session,
        owner_id=OWNER_ID,
        result=analysis,
    )

    # SELECT, two game inserts, then fingerprint.
    _, parameters = compile_sql(
        statements[3]
    )

    payloads = [
        value
        for value in parameters.values()
        if isinstance(value, dict)
        and "decision_fingerprint" in value
    ]

    assert len(payloads) == 1

    payload = payloads[0]

    assert payload["schema_version"] == (
        SCHEMA_VERSION
    )

    assert payload["player_name"] == "student"

    assert payload["summary"]["analyzed_games"] == 2

    assert len(payload["game_fingerprints"]) == 2


# ============================================================
# Missing or Inaccessible Games
# ============================================================

@pytest.mark.asyncio
async def test_missing_game_rejects_all_writes() -> None:
    analysis = build_pipeline_result()

    session, statements, _, _ = make_fake_db(
        analysis,
        matching_rows=[],
    )

    with pytest.raises(AnalysisOwnershipError):
        await persist_analysis_result(
            session,
            owner_id=OWNER_ID,
            result=analysis,
        )

    assert len(statements) == 1

    session.commit.assert_not_awaited()
    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_one_missing_game_aborts_batch() -> None:
    analysis = build_pipeline_result(
        game_count=2
    )

    first = analysis.games[0]

    session, statements, _, _ = make_fake_db(
        analysis,
        matching_rows=[
            (
                make_uuid("existing-game"),
                first.parsed_game.pgn_sha256,
            )
        ],
    )

    with pytest.raises(AnalysisOwnershipError):
        await persist_analysis_result(
            session,
            owner_id=OWNER_ID,
            result=analysis,
        )

    assert len(statements) == 1

    session.commit.assert_not_awaited()
    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_game_removed_during_write_rolls_back() -> None:
    analysis = build_pipeline_result()

    session, statements, _, _ = make_fake_db(
        analysis,
        updated_ids=[],
    )

    with pytest.raises(AnalysisOwnershipError):
        await persist_analysis_result(
            session,
            owner_id=OWNER_ID,
            result=analysis,
        )

    assert len(statements) == 4

    session.commit.assert_not_awaited()
    session.rollback.assert_awaited_once()


# ============================================================
# Database Failure Handling
# ============================================================

@pytest.mark.asyncio
async def test_database_write_failure_rolls_back() -> None:
    analysis = build_pipeline_result()

    session, statements, _, _ = make_fake_db(
        analysis,
        fail_execute_at=3,
    )

    with pytest.raises(
        AnalysisStorageUnavailable,
        match="temporarily unavailable",
    ) as error:
        await persist_analysis_result(
            session,
            owner_id=OWNER_ID,
            result=analysis,
        )

    assert len(statements) == 3

    assert "private database error" not in (
        str(error.value)
    )

    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_commit_failure_rolls_back() -> None:
    analysis = build_pipeline_result()

    session, _, _, _ = make_fake_db(
        analysis
    )

    session.commit.side_effect = SQLAlchemyError(
        "private commit error"
    )

    with pytest.raises(AnalysisStorageUnavailable):
        await persist_analysis_result(
            session,
            owner_id=OWNER_ID,
            result=analysis,
        )

    session.commit.assert_awaited_once()
    session.rollback.assert_awaited_once()


# ============================================================
# Validation Before SQL
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_owner",
    [
        None,
        "not-a-uuid",
        UUID(int=0),
    ],
)
async def test_invalid_owner_rejected_before_sql(
    invalid_owner,
) -> None:
    analysis = build_pipeline_result()

    session, statements, _, _ = make_fake_db(
        analysis
    )

    with pytest.raises(AnalysisPayloadError):
        await persist_analysis_result(
            session,
            owner_id=invalid_owner,
            result=analysis,
        )

    assert statements == []
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_analysis_rejected_before_sql() -> None:
    analysis = build_pipeline_result()

    empty = replace(
        analysis,
        games=(),
    )

    session, statements, _, _ = make_fake_db(
        analysis
    )

    with pytest.raises(AnalysisPayloadError):
        await persist_analysis_result(
            session,
            owner_id=OWNER_ID,
            result=empty,
        )

    assert statements == []


@pytest.mark.asyncio
async def test_duplicate_analysis_rejected_before_sql() -> None:
    analysis = build_pipeline_result()

    duplicated = replace(
        analysis,
        games=(
            analysis.games[0],
            analysis.games[0],
        ),
    )

    session, statements, _, _ = make_fake_db(
        analysis
    )

    with pytest.raises(AnalysisPayloadError):
        await persist_analysis_result(
            session,
            owner_id=OWNER_ID,
            result=duplicated,
        )

    assert statements == []


@pytest.mark.asyncio
async def test_invalid_engine_name_rejected() -> None:
    analysis = build_pipeline_result()

    session, statements, _, _ = make_fake_db(
        analysis
    )

    with pytest.raises(AnalysisPayloadError):
        await persist_analysis_result(
            session,
            owner_id=OWNER_ID,
            result=analysis,
            engine_name="",
        )

    assert statements == []


# ============================================================
# End of Analysis Persistence Tests
# ============================================================
