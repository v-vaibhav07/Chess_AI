
"""
ChessDNA AI — Analysis Worker Unit Tests
========================================

Tests the synchronous analysis worker used by
the authenticated Analysis API.

Covers:
- Engine configuration
- Valid stored PGN analysis
- Player matching
- Multiple games and mixed colors
- Stored fingerprint validation
- Invalid and multi-game PGN rejection
- Illegal move rejection
- Engine lifecycle

The Stockfish process is replaced by a fake service.
No real executable or database is required.
"""

from __future__ import annotations

import chess
import pytest

from app.api.v1.endpoints import analysis as analysis_api

from app.services.analysis_pipeline import (
    AnalysisPipelineError,
    PlayerIdentificationError,
)
from app.services.chess_engine import (
    PositionEvaluation,
)
from app.services.pgn_parser import (
    PGNImportError,
    parse_pgn,
)


# ============================================================
# PGN Fixtures
# ============================================================

PGN_WHITE = """
[Event "Worker Test White"]
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""

PGN_BLACK = """
[Event "Worker Test Black"]
[White "Carol"]
[Black "Alice"]
[Result "*"]

1. d4 d5 2. c4 e6 *
"""


def stored_record(pgn: str):
    game = parse_pgn(pgn)[0]

    return (
        game.pgn_text,
        game.pgn_sha256,
    )


# ============================================================
# Fake Stockfish Process
# ============================================================

@pytest.fixture
def fake_stockfish(
    monkeypatch: pytest.MonkeyPatch,
):
    instances = []

    class FakeStockfishService:
        def __init__(self, config):
            self.config = config
            self.calls = []
            self.started = False
            self.closed = False

            instances.append(self)

        def __enter__(self):
            self.started = True
            return self

        def __exit__(
            self,
            exc_type,
            exc_value,
            traceback,
        ):
            self.closed = True

        def analyze_position(
            self,
            board: chess.Board,
            *,
            perspective,
        ) -> PositionEvaluation:

            assert perspective == chess.WHITE

            self.calls.append(board.fen())

            return PositionEvaluation(
                fen=board.fen(),
                perspective="white",
                centipawns=0,
                mate_in=None,
                mate_winner=None,
                best_move_uci=None,
                principal_variation_uci=(),
                depth=10,
                terminal=board.is_game_over(
                    claim_draw=False
                ),
            )

    monkeypatch.setattr(
        analysis_api,
        "StockfishService",
        FakeStockfishService,
    )

    return instances


# ============================================================
# Successful Worker Execution
# ============================================================

def test_worker_analyzes_stored_game(
    fake_stockfish,
):
    result = analysis_api.run_stockfish_pipeline(
        [stored_record(PGN_WHITE)],
        "Alice",
        "fake-stockfish.exe",
    )

    assert result.player_name == "alice"
    assert len(result.games) == 1

    assert result.total_plies == 4
    assert result.total_positions_evaluated == 5

    assert len(fake_stockfish) == 1

    engine = fake_stockfish[0]

    assert engine.started is True
    assert engine.closed is True
    assert len(engine.calls) == 5


def test_worker_respects_engine_limits(
    fake_stockfish,
):
    analysis_api.run_stockfish_pipeline(
        [stored_record(PGN_WHITE)],
        "Alice",
        "fake-stockfish.exe",
    )

    config = fake_stockfish[0].config

    assert config.executable == "fake-stockfish.exe"
    assert config.depth == 10
    assert config.threads == 1
    assert config.hash_mb == 32
    assert config.time_limit_seconds == 0.12


def test_worker_accepts_mixed_player_colors(
    fake_stockfish,
):
    result = analysis_api.run_stockfish_pipeline(
        [
            stored_record(PGN_WHITE),
            stored_record(PGN_BLACK),
        ],
        "Alice",
        "fake-stockfish.exe",
    )

    assert len(result.games) == 2

    assert [
        item.player_color
        for item in result.games
    ] == [
        "white",
        "black",
    ]

    assert result.total_positions_evaluated == 10

    # One engine instance for the complete batch.
    assert len(fake_stockfish) == 1
    assert len(fake_stockfish[0].calls) == 10
    assert fake_stockfish[0].closed is True


def test_worker_normalizes_player_name(
    fake_stockfish,
):
    result = analysis_api.run_stockfish_pipeline(
        [stored_record(PGN_WHITE)],
        "  ALICE  ",
        "fake-stockfish.exe",
    )

    assert result.player_name == "alice"


# ============================================================
# Pre-Engine Security and Integrity Checks
# ============================================================

def test_fingerprint_mismatch_rejected_before_engine(
    fake_stockfish,
):
    content, _ = stored_record(PGN_WHITE)

    with pytest.raises(AnalysisPipelineError):
        analysis_api.run_stockfish_pipeline(
            [(content, "0" * 64)],
            "Alice",
            "fake-stockfish.exe",
        )

    assert fake_stockfish == []


def test_missing_player_rejected_before_engine(
    fake_stockfish,
):
    with pytest.raises(PlayerIdentificationError):
        analysis_api.run_stockfish_pipeline(
            [stored_record(PGN_WHITE)],
            "Unknown",
            "fake-stockfish.exe",
        )

    assert fake_stockfish == []


def test_empty_player_name_rejected_before_engine(
    fake_stockfish,
):
    with pytest.raises(PlayerIdentificationError):
        analysis_api.run_stockfish_pipeline(
            [stored_record(PGN_WHITE)],
            "   ",
            "fake-stockfish.exe",
        )

    assert fake_stockfish == []


def test_invalid_stored_pgn_rejected_before_engine(
    fake_stockfish,
):
    with pytest.raises(PGNImportError):
        analysis_api.run_stockfish_pipeline(
            [("not a valid chess game", "a" * 64)],
            "Alice",
            "fake-stockfish.exe",
        )

    assert fake_stockfish == []


def test_multiple_games_in_one_record_rejected(
    fake_stockfish,
):
    first, fingerprint = stored_record(PGN_WHITE)
    second, _ = stored_record(PGN_BLACK)

    with pytest.raises(PGNImportError):
        analysis_api.run_stockfish_pipeline(
            [(first + "\n\n" + second, fingerprint)],
            "Alice",
            "fake-stockfish.exe",
        )

    assert fake_stockfish == []


def test_illegal_move_rejected_before_engine(
    fake_stockfish,
):
    invalid = """
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Kxh8 *
"""

    with pytest.raises(PGNImportError):
        analysis_api.run_stockfish_pipeline(
            [(invalid, "a" * 64)],
            "Alice",
            "fake-stockfish.exe",
        )

    assert fake_stockfish == []


# ============================================================
# End of Analysis Worker Tests
# ============================================================
