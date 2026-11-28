
"""
ChessDNA AI — Analysis Persistence Service
===========================================

Persist completed ChessDNA analysis results using
SQLAlchemy 2.0 async sessions and PostgreSQL JSONB.

Tables:
- chess_games
- game_analyses
- decision_fingerprints

Guarantees:
- Every source game is resolved by owner + fingerprint.
- Missing or foreign games reject the entire batch.
- Results are versioned.
- Game analysis writes are duplicate-safe upserts.
- The latest fingerprint snapshot is replaced atomically.
- Game statuses update only for the verified owner.
- All changes share a single database transaction.
- Failures trigger rollback.
- Database error messages are not exposed.

The caller MUST derive owner_id from verified
authentication, never user-submitted JSON.

Fingerprint scope:
    The saved snapshot summarizes the current
    analyzed batch. It is not yet a cumulative
    re-analysis of every historical saved game.

This module performs no Stockfish analysis itself.
"""

from __future__ import annotations

import logging
import re

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import (
    func,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.game import ChessGame
from app.db.models.analysis import (
    GameAnalysis,
    DecisionFingerprintSnapshot,
)

from app.services.analysis_pipeline import (
    AnalysisPipelineResult,
    SCHEMA_VERSION,
)


logger = logging.getLogger(
    "chessdna.analysis.persistence"
)

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


# ============================================================
# Exceptions
# ============================================================

class AnalysisPersistenceError(RuntimeError):
    """Base exception for analysis storage failures."""


class AnalysisPayloadError(AnalysisPersistenceError):
    """Analysis results are invalid or inconsistent."""


class AnalysisOwnershipError(AnalysisPersistenceError):
    """Required games are not accessible to this owner."""


class AnalysisStorageUnavailable(AnalysisPersistenceError):
    """PostgreSQL could not complete the transaction."""


# ============================================================
# Return Models
# ============================================================

@dataclass(frozen=True, slots=True)
class SavedGameAnalysis:
    """Identifiers of one stored game analysis."""

    game_id: UUID
    analysis_id: UUID
    pgn_sha256: str


@dataclass(frozen=True, slots=True)
class AnalysisPersistenceResult:
    """Successful committed persistence operation."""

    owner_id: UUID
    player_name: str
    schema_version: str

    games: tuple[SavedGameAnalysis, ...]
    fingerprint_id: UUID

    @property
    def saved_game_count(self) -> int:
        return len(self.games)


# ============================================================
# Input Validation
# ============================================================

def validate_owner_id(owner_id: UUID) -> None:
    """
    Validate the authenticated owner identifier.

    This checks type only. JWT verification must
    happen in the calling API dependency.
    """

    if (
        not isinstance(owner_id, UUID)
        or owner_id.int == 0
    ):
        raise AnalysisPayloadError(
            "A valid authenticated owner ID is required."
        )


def validate_analysis_payload(
    result: AnalysisPipelineResult,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Validate a complete in-memory analysis result.

    Reject duplicate fingerprints or misaligned
    game payloads before issuing database queries.
    """

    if not isinstance(result, AnalysisPipelineResult):
        raise AnalysisPayloadError(
            "Expected an AnalysisPipelineResult."
        )

    if not result.games:
        raise AnalysisPayloadError(
            "At least one analyzed game is required."
        )

    if (
        not isinstance(result.player_name, str)
        or not result.player_name.strip()
        or len(result.player_name) > 100
    ):
        raise AnalysisPayloadError(
            "Invalid analyzed player name."
        )

    payload = result.to_storage_payload()

    if payload.get("schema_version") != SCHEMA_VERSION:
        raise AnalysisPayloadError(
            "Unsupported analysis schema version."
        )

    records = payload.get("games")

    if (
        not isinstance(records, list)
        or len(records) != len(result.games)
    ):
        raise AnalysisPayloadError(
            "Analysis game records are inconsistent."
        )

    seen_hashes: set[str] = set()

    for analyzed, record in zip(
        result.games,
        records,
    ):
        fingerprint = analyzed.parsed_game.pgn_sha256

        if (
            not isinstance(fingerprint, str)
            or SHA256_PATTERN.fullmatch(
                fingerprint
            ) is None
            or fingerprint in seen_hashes
        ):
            raise AnalysisPayloadError(
                "Invalid or duplicated game fingerprint."
            )

        seen_hashes.add(fingerprint)

        if (
            record.get("pgn_sha256") != fingerprint
            or record.get("player_color")
            != analyzed.player_color
            or record.get("ply_count")
            != analyzed.mistake_report.total_plies
            or record.get("positions_evaluated")
            != analyzed.mistake_report.positions_evaluated
        ):
            raise AnalysisPayloadError(
                "Game analysis payload does not match "
                "its source game."
            )

        moves = record.get("moves")

        if (
            not isinstance(moves, list)
            or len(moves)
            != analyzed.parsed_game.ply_count
        ):
            raise AnalysisPayloadError(
                "Move analysis count is inconsistent."
            )

    summary = payload.get("summary")

    if (
        not isinstance(summary, dict)
        or summary.get("analyzed_games")
        != len(result.games)
    ):
        raise AnalysisPayloadError(
            "Analysis summary is inconsistent."
        )

    if not isinstance(
        payload.get("decision_fingerprint"),
        dict,
    ):
        raise AnalysisPayloadError(
            "Decision Fingerprint payload is missing."
        )

    return payload, records


# ============================================================
# Database Helpers
# ============================================================

async def resolve_owned_games(
    session: AsyncSession,
    *,
    owner_id: UUID,
    fingerprints: tuple[str, ...],
) -> dict[str, UUID]:
    """
    Resolve all requested games through an owner-scoped
    SELECT query.

    Do not trust game IDs supplied by clients.
    """

    statement = (
        select(
            ChessGame.id,
            ChessGame.pgn_sha256,
        )
        .where(
            ChessGame.owner_id == owner_id,
            ChessGame.pgn_sha256.in_(
                fingerprints
            ),
        )
    )

    result = await session.execute(statement)

    mapping: dict[str, UUID] = {}

    for game_id, fingerprint in result.all():
        if fingerprint in mapping:
            raise AnalysisPersistenceError(
                "Duplicate stored game fingerprint."
            )

        mapping[fingerprint] = game_id

    if set(mapping) != set(fingerprints):
        raise AnalysisOwnershipError(
            "One or more games are missing or "
            "not accessible to the authenticated user."
        )

    return mapping


def analysis_depth(
    game_record: dict[str, Any],
    analyzed_game,
) -> int | None:
    """
    Determine the highest reported search depth.

    Terminal positions may have depth zero.
    Returns None if no positive search depth exists.
    """

    moves = analyzed_game.mistake_report.moves

    depths = [
        move.evaluation_before.depth
        for move in moves
    ]

    if moves:
        depths.append(
            moves[-1].evaluation_after.depth
        )

    positive_depths = [
        depth
        for depth in depths
        if isinstance(depth, int)
        and not isinstance(depth, bool)
        and depth > 0
    ]

    return (
        max(positive_depths)
        if positive_depths
        else None
    )


async def upsert_game_analysis(
    session: AsyncSession,
    *,
    owner_id: UUID,
    game_id: UUID,
    game_record: dict[str, Any],
    engine_name: str,
    engine_depth: int | None,
) -> UUID:
    """
    Create or replace an analysis for this owner/game.

    PostgreSQL's unique constraint prevents multiple
    records for the same schema version.
    """

    values = {
        "owner_id": owner_id,
        "game_id": game_id,
        "schema_version": SCHEMA_VERSION,
        "player_color": game_record["player_color"],
        "status": "completed",
        "engine_name": engine_name,
        "engine_depth": engine_depth,
        "moves_analyzed": game_record["ply_count"],
        "positions_evaluated": (
            game_record["positions_evaluated"]
        ),
        "analysis_payload": {
            "schema_version": SCHEMA_VERSION,
            **game_record,
        },
    }

    base = insert(GameAnalysis).values(**values)

    statement = (
        base.on_conflict_do_update(
            constraint=(
                "uq_game_analyses_owner_game_version"
            ),
            set_={
                "player_color": (
                    base.excluded.player_color
                ),
                "status": "completed",
                "engine_name": (
                    base.excluded.engine_name
                ),
                "engine_depth": (
                    base.excluded.engine_depth
                ),
                "moves_analyzed": (
                    base.excluded.moves_analyzed
                ),
                "positions_evaluated": (
                    base.excluded.positions_evaluated
                ),
                "analysis_payload": (
                    base.excluded.analysis_payload
                ),
                "updated_at": func.now(),
            },
        )
        .returning(GameAnalysis.id)
    )

    result = await session.execute(statement)

    return result.scalar_one()


async def upsert_fingerprint(
    session: AsyncSession,
    *,
    owner_id: UUID,
    pipeline_result: AnalysisPipelineResult,
    payload: dict[str, Any],
) -> UUID:
    """
    Save the latest fingerprint snapshot for this
    owner, player name and schema version.

    This snapshot describes the current analyzed batch.
    """

    summary = payload["summary"]

    fingerprint_payload = {
        "schema_version": SCHEMA_VERSION,
        "player_name": pipeline_result.player_name,
        "summary": summary,
        "game_fingerprints": [
            game.parsed_game.pgn_sha256
            for game in pipeline_result.games
        ],
        "decision_fingerprint": (
            payload["decision_fingerprint"]
        ),
    }

    values = {
        "owner_id": owner_id,
        "player_name": pipeline_result.player_name,
        "schema_version": SCHEMA_VERSION,
        "analyzed_games": len(pipeline_result.games),
        "evaluated_opportunities": (
            pipeline_result.fingerprint
            .evaluated_opportunities
        ),
        "mistake_count": (
            pipeline_result.fingerprint.mistake_count
        ),
        "fingerprint_payload": fingerprint_payload,
    }

    base = insert(
        DecisionFingerprintSnapshot
    ).values(**values)

    statement = (
        base.on_conflict_do_update(
            constraint=(
                "uq_decision_fingerprints_"
                "owner_player_version"
            ),
            set_={
                "analyzed_games": (
                    base.excluded.analyzed_games
                ),
                "evaluated_opportunities": (
                    base.excluded.evaluated_opportunities
                ),
                "mistake_count": (
                    base.excluded.mistake_count
                ),
                "fingerprint_payload": (
                    base.excluded.fingerprint_payload
                ),
                "updated_at": func.now(),
            },
        )
        .returning(
            DecisionFingerprintSnapshot.id
        )
    )

    result = await session.execute(statement)

    return result.scalar_one()


async def mark_owned_games_completed(
    session: AsyncSession,
    *,
    owner_id: UUID,
    game_ids: tuple[UUID, ...],
) -> None:
    """
    Mark exactly the owner's analyzed games completed.

    Verify every expected game was updated.
    """

    statement = (
        update(ChessGame)
        .where(
            ChessGame.owner_id == owner_id,
            ChessGame.id.in_(game_ids),
        )
        .values(
            analysis_status="completed",
            updated_at=func.now(),
        )
        .returning(ChessGame.id)
    )

    result = await session.execute(statement)

    updated_ids = set(
        result.scalars().all()
    )

    if updated_ids != set(game_ids):
        raise AnalysisOwnershipError(
            "One or more analyzed games are no "
            "longer available for updating."
        )


async def safe_rollback(
    session: AsyncSession,
) -> None:
    """Attempt rollback without exposing DB internals."""

    try:
        await session.rollback()

    except Exception as exc:
        logger.error(
            "Analysis rollback failed | error_type=%s",
            type(exc).__name__,
        )


# ============================================================
# Public Persistence Operation
# ============================================================

async def persist_analysis_result(
    session: AsyncSession,
    *,
    owner_id: UUID,
    result: AnalysisPipelineResult,
    engine_name: str = "Stockfish",
) -> AnalysisPersistenceResult:
    """
    Persist a complete pipeline result atomically.

    The supplied owner_id MUST originate from a
    verified authenticated user dependency.

    The caller retains ownership of the AsyncSession.

    Successful execution commits once.

    On any write or ownership failure, all database
    changes made in this transaction are rolled back.

    Do not call this operation on a session containing
    unrelated uncommitted work.
    """

    validate_owner_id(owner_id)

    if (
        not isinstance(engine_name, str)
        or not engine_name.strip()
        or len(engine_name) > 100
    ):
        raise AnalysisPayloadError(
            "Invalid chess engine name."
        )

    payload, records = validate_analysis_payload(
        result
    )
    records = _annotate_evaluation_perspective(records)

    fingerprints = tuple(
        record["pgn_sha256"]
        for record in records
    )

    try:
        # ----------------------------------------------------
        # 1. Verify all games belong to this user
        # ----------------------------------------------------

        owned_games = await resolve_owned_games(
            session,
            owner_id=owner_id,
            fingerprints=fingerprints,
        )

        # ----------------------------------------------------
        # 2. Store per-game analysis results
        # ----------------------------------------------------

        saved_games: list[SavedGameAnalysis] = []

        for analyzed, record in zip(
            result.games,
            records,
        ):
            fingerprint = record["pgn_sha256"]

            game_id = owned_games[fingerprint]

            depth = analysis_depth(
                record,
                analyzed,
            )

            analysis_id = await upsert_game_analysis(
                session,
                owner_id=owner_id,
                game_id=game_id,
                game_record=record,
                engine_name=engine_name,
                engine_depth=depth,
            )

            saved_games.append(
                SavedGameAnalysis(
                    game_id=game_id,
                    analysis_id=analysis_id,
                    pgn_sha256=fingerprint,
                )
            )

        # ----------------------------------------------------
        # 3. Save latest Decision Fingerprint
        # ----------------------------------------------------

        fingerprint_id = await upsert_fingerprint(
            session,
            owner_id=owner_id,
            pipeline_result=result,
            payload=payload,
        )

        # ----------------------------------------------------
        # 4. Update source-game analysis status
        # ----------------------------------------------------

        await mark_owned_games_completed(
            session,
            owner_id=owner_id,
            game_ids=tuple(
                item.game_id
                for item in saved_games
            ),
        )

        # ----------------------------------------------------
        # 5. Commit all changes together
        # ----------------------------------------------------

        await session.commit()

    except AnalysisPersistenceError:
        await safe_rollback(session)
        raise

    except SQLAlchemyError as exc:
        await safe_rollback(session)

        logger.warning(
            "Analysis database transaction failed | "
            "error_type=%s",
            type(exc).__name__,
        )

        raise AnalysisStorageUnavailable(
            "Analysis storage is temporarily unavailable."
        ) from None

    except Exception:
        await safe_rollback(session)
        raise

    logger.info(
        "Analysis saved successfully | "
        "games=%d schema=%s",
        len(saved_games),
        SCHEMA_VERSION,
    )

    return AnalysisPersistenceResult(
        owner_id=owner_id,
        player_name=result.player_name,
        schema_version=SCHEMA_VERSION,
        games=tuple(saved_games),
        fingerprint_id=fingerprint_id,
    )


# ChessDNA Step 37: explicit mover-relative evaluation metadata

def _annotate_evaluation_perspective(records):
    """Make safe copies and label serialized MoveAssessment score viewpoints.

    Both evaluation_before and evaluation_after represent the mover's POV.
    Determine the mover from FEN, not move parity; alternate-start PGNs work.
    Scores, mate distances, CPL, move grades and original payload are unchanged.
    Malformed/ambiguous source records stay unlabelled for review, never guessed.
    """
    from copy import deepcopy

    updated = deepcopy(records)
    if not isinstance(updated, list):
        return updated

    for game in updated:
        if not isinstance(game, dict):
            continue
        moves = game.get("moves")
        if not isinstance(moves, list):
            continue
        labeled = 0
        for entry in moves:
            if not isinstance(entry, dict):
                continue
            before = entry.get("fen_before")
            after = entry.get("fen_after")
            if not isinstance(before, str) or not isinstance(after, str):
                continue
            before_fields = before.split()
            after_fields = after.split()
            if len(before_fields) < 2 or len(after_fields) < 2:
                continue
            turn = before_fields[1]
            following = after_fields[1]
            if turn not in ("w", "b") or following != ("b" if turn == "w" else "w"):
                continue
            perspective = "white" if turn == "w" else "black"
            mover = entry.get("mover")
            if isinstance(mover, str) and mover.strip().lower() not in (perspective, turn):
                continue
            # Protect metadata from contradictory source labels; never relabel.
            conflicting = False
            for which in ("before", "after"):
                nested = entry.get("evaluation_" + which)
                supplied = entry.get("evaluation_" + which + "_perspective")
                if isinstance(nested, dict) and nested.get("perspective") is not None:
                    supplied = nested.get("perspective")
                if isinstance(supplied, str) and supplied.lower() not in (perspective, turn):
                    conflicting = True
                    break
                if supplied is not None and not isinstance(supplied, str):
                    conflicting = True
                    break
            if conflicting:
                continue
            for which in ("before", "after"):
                nested = entry.get("evaluation_" + which)
                if not isinstance(nested, dict):
                    continue
                if not any(k in nested for k in ("centipawns", "mate_in", "mate_winner")):
                    continue
                nested["perspective"] = perspective
                entry["evaluation_" + which + "_perspective"] = perspective
                labeled += 1
        if labeled:
            game["evaluation_perspective_contract"] = "mover_relative.v1"
    return updated
