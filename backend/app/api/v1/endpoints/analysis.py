"""ChessDNA AI — authenticated short and background chess analysis APIs.

Existing endpoints remain compatible:
  POST /analysis/run                 (short games, synchronous)
  GET  /analysis/games/{game_id}     (stored analysis)
  GET  /analysis/fingerprint         (stored fingerprint)

Step 31 development-only extended analysis:
  POST /analysis/jobs                (202, start one background game review)
  GET  /analysis/jobs/{job_id}       (poll owner-scoped job status)

Job status lives only in this single Python process; completed analysis is
saved in PostgreSQL. For production use a persistent queue and durable jobs.
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.api.dependencies import CurrentUser
from app.db.models.analysis import DecisionFingerprintSnapshot, GameAnalysis
from app.db.models.game import ChessGame
from app.db.session import get_db_session
from app.services.analysis_pipeline import (
    AnalysisBudgetError,
    AnalysisPipelineConfig,
    AnalysisPipelineError,
    ChessAnalysisPipeline,
    PlayerIdentificationError,
    SCHEMA_VERSION,
    normalize_player_name,
    resolve_player_color,
)
from app.services.analysis_persistence import (
    AnalysisOwnershipError,
    AnalysisPayloadError,
    AnalysisStorageUnavailable,
    persist_analysis_result,
)
from app.services.analysis_jobs import (
    LIMITS,
    AnalysisJob,
    JobBusyError,
    execute_analysis_job,
    job_manager,
)
from app.services.chess_engine import StockfishConfig, StockfishError, StockfishService
from app.services.pgn_parser import PGNImportError, PGNImportLimits, ParsedGame, parse_pgn

logger = logging.getLogger("chessdna.analysis.api")
router = APIRouter()
DBSession = Annotated[AsyncSession, Depends(get_db_session)]

# Existing synchronous endpoint limits remain intentionally unchanged.
MAX_GAMES = 3
MAX_PLIES_PER_GAME = 60
MAX_TOTAL_POSITIONS = 90
ENGINE_DEPTH = 10
ENGINE_TIME_SECONDS = 0.12
ENGINE_THREADS = 1
ENGINE_HASH_MB = 32


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class AnalysisRunRequest(APIModel):
    game_ids: list[UUID] = Field(min_length=1, max_length=MAX_GAMES)
    player_name: str = Field(min_length=1, max_length=100)

    @field_validator("game_ids")
    @classmethod
    def reject_duplicate_ids(cls, values: list[UUID]) -> list[UUID]:
        if len(set(values)) != len(values):
            raise ValueError("Each game ID must be unique.")
        return values


class AnalysisRunResponse(APIModel):
    saved_game_count: int
    analyzed_plies: int
    positions_evaluated: int
    fingerprint_id: UUID
    fingerprint_status: str
    pattern_count: int
    schema_version: str


class GameAnalysisResponse(APIModel):
    id: UUID
    game_id: UUID
    schema_version: str
    status: str
    player_color: str | None
    engine_name: str | None
    engine_depth: int | None
    moves_analyzed: int
    positions_evaluated: int
    analysis_payload: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


class FingerprintResponse(APIModel):
    id: UUID
    player_name: str
    schema_version: str
    analyzed_games: int
    evaluated_opportunities: int
    mistake_count: int
    fingerprint_payload: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class ExtendedAnalysisRequest(APIModel):
    """One saved game and one player, verified against authenticated ownership."""
    game_id: UUID
    player_name: str = Field(min_length=1, max_length=100)


class ExtendedAnalysisJobResponse(APIModel):
    job_id: UUID
    game_id: UUID
    status: Literal["queued", "running", "succeeded", "failed"]
    created_at: datetime
    finished_at: datetime | None
    analyzed_plies: int | None
    positions_evaluated: int | None
    total_positions: int | None
    completed_positions: int
    progress_percent: int
    fingerprint_id: UUID | None
    error: str | None


def job_response(job: AnalysisJob) -> ExtendedAnalysisJobResponse:
    # Never expose owner_id, connection strings, PGNs or raw exceptions.
    return ExtendedAnalysisJobResponse(
        job_id=job.id,
        game_id=job.game_id,
        status=job.status,
        created_at=job.created_at,
        finished_at=job.finished_at,
        analyzed_plies=job.analyzed_plies,
        positions_evaluated=job.positions_evaluated,
        total_positions=job.total_positions,
        completed_positions=job.completed_positions,
        progress_percent=job.progress_percent,
        fingerprint_id=job.fingerprint_id,
        error=job.error,
    )


def storage_unavailable() -> HTTPException:
    return HTTPException(status_code=503, detail="Analysis storage is temporarily unavailable.")


def resource_not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Requested analysis resource not found.")


# ----------------------------------------------------------------------
# Existing synchronous worker (used by your already passing test suite).
# ----------------------------------------------------------------------
def run_stockfish_pipeline(
    records: list[tuple[str, str]],
    player_name: str,
    executable: str,
):
    parsed_games: list[ParsedGame] = []
    position_count = 0
    normalized_name = normalize_player_name(player_name)
    limits = PGNImportLimits(max_games=1, max_plies_per_game=MAX_PLIES_PER_GAME)
    for stored_pgn, stored_hash in records:
        parsed = parse_pgn(stored_pgn, limits=limits)
        if len(parsed) != 1:
            raise AnalysisPipelineError("A stored record must contain one game.")
        game = parsed[0]
        if game.pgn_sha256 != stored_hash:
            raise AnalysisPipelineError("Stored game fingerprint does not match.")
        resolve_player_color(game, normalized_name)
        position_count += game.ply_count + 1
        if position_count > MAX_TOTAL_POSITIONS:
            raise AnalysisBudgetError("Too many positions for one analysis request.")
        parsed_games.append(game)

    config = StockfishConfig(
        executable=executable,
        depth=ENGINE_DEPTH,
        time_limit_seconds=ENGINE_TIME_SECONDS,
        threads=ENGINE_THREADS,
        hash_mb=ENGINE_HASH_MB,
    )
    pipeline_config = AnalysisPipelineConfig(
        max_games=MAX_GAMES,
        max_plies_per_game=MAX_PLIES_PER_GAME,
        max_total_positions=MAX_TOTAL_POSITIONS,
    )
    with StockfishService(config) as engine:
        pipeline = ChessAnalysisPipeline(engine, config=pipeline_config)
        return pipeline.analyze_games(parsed_games, player_name=normalized_name)


@router.post(
    "/run",
    response_model=AnalysisRunResponse,
    summary="Analyze a small batch of imported chess games",
    responses={
        401: {"description": "Authentication required."},
        404: {"description": "Saved game not found."},
        409: {"description": "Stored game data inconsistent."},
        413: {"description": "Analysis budget exceeded."},
        422: {"description": "Invalid analysis request."},
        503: {"description": "Engine or storage unavailable."},
    },
)
async def run_analysis(
    body: AnalysisRunRequest,
    current_user: CurrentUser,
    session: DBSession,
) -> AnalysisRunResponse:
    try:
        normalized_name = normalize_player_name(body.player_name)
    except PlayerIdentificationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    statement = select(ChessGame).where(
        ChessGame.owner_id == current_user.id,
        ChessGame.id.in_(body.game_ids),
    )
    try:
        query_result = await session.execute(statement)
        rows = query_result.scalars().all()
        saved_records = {game.id: (game.pgn_text, game.pgn_sha256) for game in rows}
        await session.rollback()
    except SQLAlchemyError as exc:
        await session.rollback()
        logger.warning("Stored game lookup failed | error_type=%s", type(exc).__name__)
        raise storage_unavailable() from None

    if len(saved_records) != len(body.game_ids):
        raise resource_not_found()
    records = [saved_records[game_id] for game_id in body.game_ids]
    executable = os.getenv("CHESSDNA_STOCKFISH_PATH", "stockfish")

    try:
        result = await run_in_threadpool(
            run_stockfish_pipeline, records, normalized_name, executable,
        )
    except AnalysisBudgetError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from None
    except PlayerIdentificationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (PGNImportError, AnalysisPipelineError):
        logger.warning("Stored PGN failed analysis validation.")
        raise HTTPException(
            status_code=409,
            detail="One or more stored games could not be verified for analysis.",
        ) from None
    except StockfishError as exc:
        logger.warning("Stockfish execution failed | error_type=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Stockfish analysis is unavailable.") from None

    try:
        saved = await persist_analysis_result(
            session, owner_id=current_user.id, result=result, engine_name="Stockfish",
        )
    except AnalysisOwnershipError:
        raise resource_not_found() from None
    except AnalysisPayloadError:
        raise HTTPException(
            status_code=409,
            detail="Analysis results could not be validated for storage.",
        ) from None
    except AnalysisStorageUnavailable:
        raise storage_unavailable() from None

    logger.info("Authenticated analysis completed | games=%d", saved.saved_game_count)
    return AnalysisRunResponse(
        saved_game_count=saved.saved_game_count,
        analyzed_plies=result.total_plies,
        positions_evaluated=result.total_positions_evaluated,
        fingerprint_id=saved.fingerprint_id,
        fingerprint_status=result.fingerprint.status,
        pattern_count=len(result.fingerprint.patterns),
        schema_version=SCHEMA_VERSION,
    )


@router.get(
    "/games/{game_id}",
    response_model=GameAnalysisResponse,
    summary="Get saved game analysis",
)
async def get_game_analysis(
    game_id: UUID,
    current_user: CurrentUser,
    session: DBSession,
) -> GameAnalysisResponse:
    statement = select(GameAnalysis).where(
        GameAnalysis.owner_id == current_user.id,
        GameAnalysis.game_id == game_id,
        GameAnalysis.schema_version == SCHEMA_VERSION,
    )
    try:
        result = await session.execute(statement)
        analysis = result.scalar_one_or_none()
    except SQLAlchemyError as exc:
        logger.warning("Game analysis lookup failed | error_type=%s", type(exc).__name__)
        raise storage_unavailable() from None
    if analysis is None:
        raise resource_not_found()
    return GameAnalysisResponse.model_validate(analysis)


@router.get(
    "/fingerprint",
    response_model=FingerprintResponse,
    summary="Get my Decision Fingerprint",
)
async def get_decision_fingerprint(
    current_user: CurrentUser,
    session: DBSession,
    player_name: Annotated[str, Query(min_length=1, max_length=100)],
) -> FingerprintResponse:
    try:
        normalized_name = normalize_player_name(player_name)
    except PlayerIdentificationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    statement = select(DecisionFingerprintSnapshot).where(
        DecisionFingerprintSnapshot.owner_id == current_user.id,
        DecisionFingerprintSnapshot.player_name == normalized_name,
        DecisionFingerprintSnapshot.schema_version == SCHEMA_VERSION,
    )
    try:
        result = await session.execute(statement)
        fingerprint = result.scalar_one_or_none()
    except SQLAlchemyError as exc:
        logger.warning("Fingerprint lookup failed | error_type=%s", type(exc).__name__)
        raise storage_unavailable() from None
    if fingerprint is None:
        raise resource_not_found()
    return FingerprintResponse.model_validate(fingerprint)


# ----------------------------------------------------------------------
# Step 31: bounded, non-blocking review for a longer saved Chess.com game.
# ----------------------------------------------------------------------
@router.post(
    "/jobs",
    status_code=202,
    response_model=ExtendedAnalysisJobResponse,
    summary="Start an extended Stockfish review (development worker)",
    description=(
        "Starts a background review for one owner-scoped saved game, up to "
        "256 half-moves. Poll GET /analysis/jobs/{job_id}. "
        "Job status is in memory; saved results are stored in PostgreSQL."
    ),
    responses={
        401: {"description": "Authentication required."},
        404: {"description": "Game not found in this account."},
        409: {"description": "Server already has an active analysis job."},
        413: {"description": "Stored PGN is too large."},
        422: {"description": "Invalid player or game identifier."},
        503: {"description": "Database unavailable."},
    },
)
async def start_extended_analysis(
    body: ExtendedAnalysisRequest,
    current_user: CurrentUser,
    session: DBSession,
) -> ExtendedAnalysisJobResponse:
    try:
        normalized_name = normalize_player_name(body.player_name)
    except PlayerIdentificationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    statement = select(ChessGame).where(
        ChessGame.id == body.game_id,
        ChessGame.owner_id == current_user.id,
    )
    try:
        result = await session.execute(statement)
        record = result.scalar_one_or_none()
        stored_pgn = record.pgn_text if record is not None else None
        stored_hash = record.pgn_sha256 if record is not None else None
        db_engine = session.bind
        await session.rollback()
    except SQLAlchemyError as exc:
        logger.warning("Extended game lookup failed | error_type=%s", type(exc).__name__)
        await session.rollback()
        raise storage_unavailable() from None

    if record is None:
        raise resource_not_found()
    if not isinstance(stored_pgn, str) or not isinstance(stored_hash, str):
        raise HTTPException(status_code=409, detail="Stored game data is invalid.")
    if len(stored_pgn.encode("utf-8")) > LIMITS.max_pgn_bytes:
        raise HTTPException(status_code=413, detail="This game exceeds the extended PGN size limit.")
    if not isinstance(db_engine, AsyncEngine):
        logger.error("Extended analysis requires an async engine-bound session.")
        raise storage_unavailable()

    try:
        job = job_manager.create(
            owner_id=current_user.id, game_id=body.game_id, player_name=normalized_name,
        )
    except JobBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc), headers={"Retry-After": "10"}) from None

    task = asyncio.create_task(
        execute_analysis_job(
            job, stored_pgn=stored_pgn, stored_sha256=stored_hash,
            db_engine=db_engine,
        ),
        name=f"chessdna-review-{str(job.id)[-8:]}",
    )
    job_manager.attach(job, task)
    return job_response(job)


@router.get(
    "/jobs/{job_id}",
    response_model=ExtendedAnalysisJobResponse,
    summary="Get my extended analysis job status",
)
async def get_extended_analysis_job(
    job_id: UUID,
    current_user: CurrentUser,
) -> ExtendedAnalysisJobResponse:
    job = job_manager.get(owner_id=current_user.id, job_id=job_id)
    if job is None:
        raise resource_not_found()
    return job_response(job)
