"""ChessDNA AI — Step 46: bounded multi-game Decision DNA analysis.

This module provides a *blocking*, database-independent worker. A future
owner-scoped API must load the authenticated user's games, execute this worker
in a background thread, and persist its result using persist_analysis_result.

No network, database, or account access is performed here. The worker never
assumes that a client-supplied game ID proves ownership.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence
from uuid import UUID

from app.services.analysis_pipeline import (
    AnalysisBudgetError,
    AnalysisPipelineConfig,
    AnalysisPipelineResult,
    ChessAnalysisPipeline,
    normalize_player_name,
    resolve_player_color,
)
from app.services.chess_engine import StockfishConfig, StockfishService
from app.services.pgn_parser import PGNImportLimits, ParsedGame, parse_pgn


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True, slots=True)
class StoredGameForDNA:
    """Game previously loaded from an authenticated owner's database records."""

    game_id: UUID
    pgn_text: str
    pgn_sha256: str


@dataclass(frozen=True, slots=True)
class MultiGameLimits:
    """Conservative per-batch limits for one local Stockfish process."""

    min_games: int = 3
    max_games: int = 5
    max_plies_per_game: int = 256
    max_total_positions: int = 450
    max_total_pgn_bytes: int = 400_000
    engine_depth: int = 8
    engine_time_seconds: float = 0.08
    engine_threads: int = 1
    engine_hash_mb: int = 32

    def __post_init__(self) -> None:
        if not 3 <= self.min_games <= self.max_games <= 10:
            raise ValueError("Require between 3 and 10 distinct games per batch.")
        if not 1 <= self.max_plies_per_game <= 256:
            raise ValueError("Individual game limit must be 1–256 plies.")
        if not self.max_games * 2 <= self.max_total_positions <= 500:
            raise ValueError("Total position budget must be at most 500.")
        if not 1024 <= self.max_total_pgn_bytes <= 2_000_000:
            raise ValueError("Invalid total PGN byte budget.")
        if not 1 <= self.engine_depth <= 24:
            raise ValueError("Invalid Stockfish depth.")
        if not 0.01 <= self.engine_time_seconds <= 2.0:
            raise ValueError("Invalid per-position engine time.")
        if self.engine_threads != 1:
            raise ValueError("The multi-game worker uses exactly one Stockfish thread.")
        if not 16 <= self.engine_hash_mb <= 128:
            raise ValueError("Invalid Stockfish memory budget.")


DEFAULT_LIMITS = MultiGameLimits()


@dataclass(frozen=True, slots=True)
class ValidatedBatch:
    player_name: str
    parsed_games: tuple[ParsedGame, ...]
    total_positions: int
    game_ids: tuple[UUID, ...]


class _CountingEngine:
    """Track completed positions without modifying Stockfish evaluations."""

    def __init__(self, engine: StockfishService, on_position: Callable[[int], None] | None):
        self._engine = engine
        self._callback = on_position
        self._count = 0

    def analyze_position(self, *args, **kwargs):
        evaluation = self._engine.analyze_position(*args, **kwargs)
        self._count += 1
        if self._callback is not None:
            self._callback(self._count)
        return evaluation

    def __getattr__(self, key: str):
        return getattr(self._engine, key)


def validate_dna_batch(
    records: Sequence[StoredGameForDNA],
    player_name: str,
    *,
    limits: MultiGameLimits = DEFAULT_LIMITS,
) -> ValidatedBatch:
    """Validate all records before allocating the Stockfish engine.

    The caller MUST fetch these records with an owner_id-scoped SQL query.
    Duplicate games are rejected to avoid inflating recurring-pattern evidence.
    """
    if not isinstance(records, (list, tuple)):
        raise ValueError("The batch must be a list or tuple of saved games.")
    if not limits.min_games <= len(records) <= limits.max_games:
        raise AnalysisBudgetError(
            f"Choose {limits.min_games}–{limits.max_games} distinct saved games for Decision DNA."
        )
    normalized = normalize_player_name(player_name)
    seen_ids: set[UUID] = set()
    seen_hashes: set[str] = set()
    parsed_games: list[ParsedGame] = []
    game_ids: list[UUID] = []
    total_bytes = 0
    total_positions = 0

    for record in records:
        if not isinstance(record, StoredGameForDNA):
            raise ValueError("The batch contains an invalid saved-game record.")
        if not isinstance(record.game_id, UUID) or record.game_id.int == 0:
            raise ValueError("A saved game ID is invalid.")
        if record.game_id in seen_ids:
            raise ValueError("The same saved game was selected twice.")
        seen_ids.add(record.game_id)

        if not isinstance(record.pgn_sha256, str) or _SHA256.fullmatch(record.pgn_sha256) is None:
            raise ValueError("A saved game's SHA-256 fingerprint is invalid.")
        if record.pgn_sha256 in seen_hashes:
            raise ValueError("Duplicate PGN content cannot count as different games.")
        seen_hashes.add(record.pgn_sha256)

        if not isinstance(record.pgn_text, str) or not record.pgn_text.strip():
            raise ValueError("A saved game has no PGN content.")
        total_bytes += len(record.pgn_text.encode("utf-8"))
        if total_bytes > limits.max_total_pgn_bytes:
            raise AnalysisBudgetError("The total batch PGN byte budget was exceeded.")

        parsed = parse_pgn(
            record.pgn_text,
            limits=PGNImportLimits(max_games=1, max_plies_per_game=limits.max_plies_per_game),
        )
        if len(parsed) != 1:
            raise ValueError("Each saved record must contain exactly one chess game.")
        game = parsed[0]
        if game.pgn_sha256 != record.pgn_sha256:
            raise ValueError("A stored PGN does not match its saved SHA-256 fingerprint.")
        resolve_player_color(game, normalized)
        total_positions += game.ply_count + 1
        if total_positions > limits.max_total_positions:
            raise AnalysisBudgetError("The combined position budget was exceeded.")
        parsed_games.append(game)
        game_ids.append(record.game_id)

    return ValidatedBatch(
        player_name=normalized,
        parsed_games=tuple(parsed_games),
        total_positions=total_positions,
        game_ids=tuple(game_ids),
    )


def analyze_dna_batch(
    records: Sequence[StoredGameForDNA],
    player_name: str,
    *,
    executable: str,
    limits: MultiGameLimits = DEFAULT_LIMITS,
    on_validated: Callable[[int], None] | None = None,
    on_position: Callable[[int], None] | None = None,
) -> AnalysisPipelineResult:
    """Analyze a multi-game batch with ONE Stockfish process.

    Run in a dedicated thread (asyncio.to_thread) or a durable queue worker.
    Persist the returned AnalysisPipelineResult in one owner-scoped DB
    transaction through ``persist_analysis_result`` after validation.
    """
    batch = validate_dna_batch(records, player_name, limits=limits)
    if not isinstance(executable, str) or not executable.strip():
        raise ValueError("A server-configured Stockfish executable is required.")
    if on_validated is not None:
        on_validated(batch.total_positions)

    config = StockfishConfig(
        executable=executable,
        depth=limits.engine_depth,
        time_limit_seconds=limits.engine_time_seconds,
        threads=limits.engine_threads,
        hash_mb=limits.engine_hash_mb,
    )
    pipeline_config = AnalysisPipelineConfig(
        max_games=limits.max_games,
        max_plies_per_game=limits.max_plies_per_game,
        max_total_positions=limits.max_total_positions,
    )
    with StockfishService(config) as engine:
        worker = _CountingEngine(engine, on_position)
        pipeline = ChessAnalysisPipeline(worker, config=pipeline_config)
        return pipeline.analyze_games(list(batch.parsed_games), player_name=batch.player_name)
