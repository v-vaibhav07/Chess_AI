"""ChessDNA: bounded, full-game Stockfish analysis worker (Step 30).

Pure synchronous worker: execute inside a dedicated background thread or worker
process, NEVER directly on the FastAPI event loop. It does not write to SQL.

The job API, durable queue, and progress updates will be implemented separately.
The result is an existing AnalysisPipelineResult compatible with
persist_analysis_result(session, owner_id=..., result=...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from app.services.analysis_pipeline import (
    AnalysisBudgetError,
    AnalysisPipelineConfig,
    AnalysisPipelineResult,
    ChessAnalysisPipeline,
    normalize_player_name,
    resolve_player_color,
)
from app.services.chess_engine import StockfishConfig, StockfishService
from app.services.pgn_parser import PGNImportLimits, parse_pgn


@dataclass(frozen=True, slots=True)
class LongGameLimits:
    """Single-game work budget. One PGN may be longer than a normal chess game."""

    max_plies: int = 256
    max_pgn_bytes: int = 256_000
    max_positions: int = 257
    engine_depth: int = 10
    engine_time_seconds: float = 0.12
    engine_threads: int = 1
    engine_hash_mb: int = 32

    def __post_init__(self) -> None:
        if not (1 <= self.max_plies <= 512):
            raise ValueError('max_plies must be between 1 and 512')
        if not (1024 <= self.max_pgn_bytes <= 2_000_000):
            raise ValueError('max_pgn_bytes must be between 1 KiB and 2 MB')
        if not (2 <= self.max_positions <= 513):
            raise ValueError('max_positions must be between 2 and 513')
        if not (1 <= self.engine_depth <= 24):
            raise ValueError('engine_depth must be between 1 and 24')
        if not (0.01 <= self.engine_time_seconds <= 2.0):
            raise ValueError('engine_time_seconds must be between 0.01 and 2.0')
        if self.engine_threads != 1:
            raise ValueError('long-game jobs must use exactly one engine thread')
        if not (16 <= self.engine_hash_mb <= 128):
            raise ValueError('engine_hash_mb must be between 16 and 128')


DEFAULT_LIMITS = LongGameLimits()


def validate_long_game(
    pgn: str,
    player_name: str,
    *,
    expected_sha256: str | None = None,
    limits: LongGameLimits = DEFAULT_LIMITS,
):
    """Validate untrusted stored content before starting a chess engine.

    The caller should first verify that the PGN was selected from a game owned
    by the authenticated user. The optional fingerprint guards against wrong
    or changed stored content.
    """
    if not isinstance(pgn, str) or not pgn.strip():
        raise ValueError('A nonempty saved PGN is required.')
    if len(pgn.encode('utf-8')) > limits.max_pgn_bytes:
        raise AnalysisBudgetError('PGN exceeds the long-game byte limit.')
    if expected_sha256 is not None and (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(c not in '0123456789abcdef' for c in expected_sha256)
    ):
        raise ValueError('Invalid expected PGN fingerprint.')

    normalized_player = normalize_player_name(player_name)
    parsed = parse_pgn(
        pgn,
        limits=PGNImportLimits(
            max_games=1,
            max_plies_per_game=limits.max_plies,
        ),
    )
    if len(parsed) != 1:
        raise ValueError('Exactly one saved chess game is required.')
    game = parsed[0]
    if game.ply_count + 1 > limits.max_positions:
        raise AnalysisBudgetError('Game exceeds the long-game position budget.')
    if expected_sha256 is not None and game.pgn_sha256 != expected_sha256:
        raise ValueError('Stored PGN fingerprint does not match the selected game.')
    resolve_player_color(game, normalized_player)
    return game, normalized_player


def analyze_long_game(
    pgn: str,
    player_name: str,
    *,
    executable: str,
    expected_sha256: str | None = None,
    limits: LongGameLimits = DEFAULT_LIMITS,
    on_validated: Callable[[int], None] | None = None,
) -> AnalysisPipelineResult:
    """Analyze one complete game; return result without writing to the DB.

    Do not call from an async route directly: this function blocks for the
    duration of a Stockfish run. The optional callback only reports that input
    validation has finished; it is NOT move-level progress reporting.
    """
    game, normalized_player = validate_long_game(
        pgn,
        player_name,
        expected_sha256=expected_sha256,
        limits=limits,
    )
    if not isinstance(executable, str) or not executable.strip():
        raise ValueError('A server-configured Stockfish executable is required.')
    if on_validated is not None:
        on_validated(game.ply_count)

    engine_config = StockfishConfig(
        executable=executable,
        depth=limits.engine_depth,
        time_limit_seconds=limits.engine_time_seconds,
        threads=limits.engine_threads,
        hash_mb=limits.engine_hash_mb,
    )
    pipeline_config = AnalysisPipelineConfig(
        max_games=1,
        max_plies_per_game=limits.max_plies,
        max_total_positions=limits.max_positions,
    )
    with StockfishService(engine_config) as engine:
        pipeline = ChessAnalysisPipeline(engine, config=pipeline_config)
        return pipeline.analyze_games([game], player_name=normalized_player)
