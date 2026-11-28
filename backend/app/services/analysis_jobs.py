"""ChessDNA AI: bounded in-process background Stockfish review jobs (Step 31).

Development only.  Job statuses are kept in memory and lost if Uvicorn reloads
or restarts; completed analyses are saved in PostgreSQL by the existing
``persist_analysis_result`` transaction. Run ONE Uvicorn worker for these jobs.

Replace this manager with a durable job table and queue before production.
"""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Literal
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.services.analysis_pipeline import (
    AnalysisBudgetError,
    AnalysisPipelineConfig,
    AnalysisPipelineError,
    ChessAnalysisPipeline,
    PlayerIdentificationError,
)
from app.services.analysis_persistence import (
    AnalysisOwnershipError,
    AnalysisPayloadError,
    AnalysisStorageUnavailable,
    persist_analysis_result,
)
from app.services.chess_engine import StockfishConfig, StockfishError, StockfishService
from app.services.long_game_analysis import LongGameLimits, validate_long_game
from app.services.pgn_parser import PGNImportError

logger = logging.getLogger("chessdna.analysis.jobs")

# Limit one job at a time on this single-process local development server.
MAX_ACTIVE_JOBS = 1
JOB_TTL = timedelta(minutes=30)
LIMITS = LongGameLimits(
    max_plies=256,
    max_positions=257,
    max_pgn_bytes=256_000,
    engine_depth=10,
    engine_time_seconds=0.10,
    engine_threads=1,
    engine_hash_mb=32,
)

JobStatus = Literal["queued", "running", "succeeded", "failed"]


class JobBusyError(RuntimeError):
    """The local worker already has a running/queued game review."""


@dataclass(slots=True)
class AnalysisJob:
    id: UUID
    owner_id: UUID
    game_id: UUID
    player_name: str
    status: JobStatus = "queued"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    total_positions: int | None = None
    completed_positions: int = 0
    analyzed_plies: int | None = None
    positions_evaluated: int | None = None
    fingerprint_id: UUID | None = None
    error: str | None = None
    task: asyncio.Task[None] | None = field(default=None, repr=False)

    @property
    def progress_percent(self) -> int:
        if self.status == "succeeded":
            return 100
        if not self.total_positions:
            return 0
        # 100% means DB transaction committed, not simply engine finished.
        return min(99, int(100 * self.completed_positions / self.total_positions))


class AnalysisJobManager:
    """Owner-scoped, bounded registry. Used with exactly one ASGI event loop."""

    def __init__(self) -> None:
        self._jobs: dict[UUID, AnalysisJob] = {}

    def _prune(self) -> None:
        cutoff = datetime.now(timezone.utc) - JOB_TTL
        for job_id, job in list(self._jobs.items()):
            if job.finished_at is not None and job.finished_at < cutoff:
                del self._jobs[job_id]

    def create(self, *, owner_id: UUID, game_id: UUID, player_name: str) -> AnalysisJob:
        # No await between checking capacity and inserting: atomic per event loop.
        self._prune()
        if sum(j.status in ("queued", "running") for j in self._jobs.values()) >= MAX_ACTIVE_JOBS:
            raise JobBusyError("A review is already running. Try again after it finishes.")
        job = AnalysisJob(id=uuid4(), owner_id=owner_id, game_id=game_id, player_name=player_name)
        self._jobs[job.id] = job
        return job

    def attach(self, job: AnalysisJob, task: asyncio.Task[None]) -> None:
        job.task = task  # Keep a strong task reference until job expiry.

    def get(self, *, owner_id: UUID, job_id: UUID) -> AnalysisJob | None:
        self._prune()
        job = self._jobs.get(job_id)
        return job if job is not None and job.owner_id == owner_id else None

    def start(self, job: AnalysisJob) -> None:
        job.status = "running"

    def validated(self, job: AnalysisJob, position_count: int) -> None:
        if job.status == "running":
            job.total_positions = position_count

    def progressed(self, job: AnalysisJob, position_count: int) -> None:
        if job.status == "running":
            job.completed_positions = max(job.completed_positions, position_count)

    def succeed(self, job: AnalysisJob, *, plies: int, positions: int, fingerprint_id: UUID) -> None:
        job.status = "succeeded"
        job.analyzed_plies = plies
        job.positions_evaluated = positions
        job.fingerprint_id = fingerprint_id
        job.total_positions = positions
        job.completed_positions = positions
        job.finished_at = datetime.now(timezone.utc)

    def fail(self, job: AnalysisJob, message: str) -> None:
        job.status = "failed"
        job.error = message
        job.finished_at = datetime.now(timezone.utc)


job_manager = AnalysisJobManager()


class _ProgressEngine:
    """Noninvasive proxy: counts finished position evaluations."""

    def __init__(self, engine: StockfishService, on_position: Callable[[int], None]):
        self._engine = engine
        self._on_position = on_position
        self._completed = 0

    def analyze_position(self, *args, **kwargs):
        result = self._engine.analyze_position(*args, **kwargs)
        self._completed += 1
        self._on_position(self._completed)
        return result

    def __getattr__(self, name: str):
        return getattr(self._engine, name)


def run_long_stockfish(
    stored_pgn: str,
    stored_sha256: str,
    player_name: str,
    executable: str,
    *,
    on_validated: Callable[[int], None] | None = None,
    on_position: Callable[[int], None] | None = None,
):
    """Blocking worker; validates stored PGN and hash BEFORE engine startup."""
    game, normalized = validate_long_game(
        stored_pgn,
        player_name,
        expected_sha256=stored_sha256,
        limits=LIMITS,
    )
    if not isinstance(executable, str) or not executable.strip():
        raise ValueError("Stockfish executable is not configured.")
    if on_validated:
        on_validated(game.ply_count + 1)

    engine_config = StockfishConfig(
        executable=executable,
        depth=LIMITS.engine_depth,
        time_limit_seconds=LIMITS.engine_time_seconds,
        threads=LIMITS.engine_threads,
        hash_mb=LIMITS.engine_hash_mb,
    )
    pipeline_config = AnalysisPipelineConfig(
        max_games=1,
        max_plies_per_game=LIMITS.max_plies,
        max_total_positions=LIMITS.max_positions,
    )
    with StockfishService(engine_config) as raw_engine:
        engine = _ProgressEngine(raw_engine, on_position or (lambda count: None))
        return ChessAnalysisPipeline(engine, config=pipeline_config).analyze_games(
            [game], player_name=normalized,
        )


def safe_error_message(exc: Exception) -> str:
    """Never return exception strings that might expose paths, PGN, or SQL."""
    if isinstance(exc, AnalysisBudgetError):
        return "This game exceeds the 256-half-move review limit."
    if isinstance(exc, PGNImportError):
        return "The saved game's chess notation is invalid or unsupported."
    if isinstance(exc, PlayerIdentificationError):
        return "The player name does not match this game's PGN headers."
    if isinstance(exc, AnalysisOwnershipError):
        return "The game is no longer accessible to this account."
    if isinstance(exc, (AnalysisPipelineError, AnalysisPayloadError, ValueError)):
        return "The game or analysis failed validation."
    if isinstance(exc, StockfishError):
        return "The Stockfish engine could not complete this review."
    if isinstance(exc, AnalysisStorageUnavailable):
        return "The database could not save this analysis."
    return "The analysis failed. Check the FastAPI server logs."


async def execute_analysis_job(
    job: AnalysisJob,
    *,
    stored_pgn: str,
    stored_sha256: str,
    db_engine: AsyncEngine,
) -> None:
    """Analyze in a worker thread and save with a NEW, owner-scoped DB session."""
    job_manager.start(job)
    loop = asyncio.get_running_loop()
    try:
        executable = os.getenv("CHESSDNA_STOCKFISH_PATH", "stockfish")

        def validated(total: int) -> None:
            loop.call_soon_threadsafe(job_manager.validated, job, total)

        def progressed(completed: int) -> None:
            loop.call_soon_threadsafe(job_manager.progressed, job, completed)

        analysis = await asyncio.to_thread(
            run_long_stockfish,
            stored_pgn,
            stored_sha256,
            job.player_name,
            executable,
            on_validated=validated,
            on_position=progressed,
        )
        # Never reuse a request-scoped session after the HTTP request finishes.
        factory = async_sessionmaker(bind=db_engine, expire_on_commit=False)
        async with factory() as session:
            saved = await persist_analysis_result(
                session,
                owner_id=job.owner_id,
                result=analysis,
                engine_name="Stockfish",
            )
        job_manager.succeed(
            job,
            plies=analysis.total_plies,
            positions=analysis.total_positions_evaluated,
            fingerprint_id=saved.fingerprint_id,
        )
        logger.info("Long-game analysis committed | job_suffix=%s plies=%d", str(job.id)[-8:], analysis.total_plies)
    except asyncio.CancelledError:
        job_manager.fail(job, "Review interrupted by server shutdown.")
        raise
    except Exception as exc:
        logger.exception("Long-game analysis failed | job_suffix=%s error_type=%s", str(job.id)[-8:], type(exc).__name__)
        job_manager.fail(job, safe_error_message(exc))
