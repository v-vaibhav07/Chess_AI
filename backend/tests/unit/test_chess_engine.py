
"""
ChessDNA AI — Stockfish Service Unit Tests
==========================================

Tests:
- Engine resource configuration
- Missing executable handling
- Process lifecycle and cleanup
- White/black evaluation perspectives
- Principal variation extraction
- Mate detection
- Invalid chess positions and moves
- Centipawn loss calculations
- Terminal position handling
- Sanitized engine failures

Stockfish is mocked. No real engine process,
network access, or PostgreSQL connection is needed.
"""

from __future__ import annotations

import shutil

import chess
import chess.engine
import pytest

from app.services.chess_engine import (
    InvalidChessPosition,
    StockfishAnalysisError,
    StockfishConfig,
    StockfishService,
    StockfishUnavailable,
)


# ============================================================
# Fake UCI Engine
# ============================================================

class FakeUCIEngine:
    """Minimal deterministic replacement for Stockfish."""

    def __init__(self) -> None:
        self.responses: list[dict] = []
        self.requests: list[str] = []
        self.limits: list[chess.engine.Limit] = []

        self.options = {
            "Threads": object(),
            "Hash": object(),
        }

        self.configured_options: dict = {}

        self.quit_calls = 0

        self.failure: Exception | None = None

    def configure(self, options: dict) -> None:
        self.configured_options.update(options)

    def analyse(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        *,
        info,
    ) -> dict:
        self.requests.append(board.fen())
        self.limits.append(limit)

        if self.failure is not None:
            raise self.failure

        if not self.responses:
            raise AssertionError(
                "Fake engine has no queued evaluation."
            )

        return self.responses.pop(0)

    def quit(self) -> None:
        self.quit_calls += 1


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def fake_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> FakeUCIEngine:
    """Replace subprocess startup with a fake UCI engine."""

    engine = FakeUCIEngine()

    monkeypatch.setattr(
        shutil,
        "which",
        lambda _: "/mock/stockfish",
    )

    monkeypatch.setattr(
        chess.engine.SimpleEngine,
        "popen_uci",
        lambda *args, **kwargs: engine,
    )

    return engine


# ============================================================
# Engine Response Factories
# ============================================================

def cp_info(
    centipawns: int,
    *,
    score_color: chess.Color = chess.WHITE,
    pv: tuple[str, ...] = ("e2e4",),
    depth: int = 12,
) -> dict:
    """Construct a standard centipawn engine response."""

    return {
        "score": chess.engine.PovScore(
            chess.engine.Cp(centipawns),
            score_color,
        ),
        "pv": [
            chess.Move.from_uci(move)
            for move in pv
        ],
        "depth": depth,
    }


def mate_info(
    mate_in: int,
    *,
    score_color: chess.Color = chess.WHITE,
    pv: tuple[str, ...] = ("e2e4",),
) -> dict:
    """Construct a forced-mate engine response."""

    return {
        "score": chess.engine.PovScore(
            chess.engine.Mate(mate_in),
            score_color,
        ),
        "pv": [
            chess.Move.from_uci(move)
            for move in pv
        ],
        "depth": 12,
    }


# ============================================================
# Configuration Tests
# ============================================================

@pytest.mark.parametrize(
    "overrides",
    [
        {"depth": 0},
        {"depth": 41},
        {"threads": 0},
        {"hash_mb": 0},
        {"time_limit_seconds": 0},
        {"time_limit_seconds": 9},
        {"executable": ""},
    ],
)
def test_invalid_engine_configuration(
    overrides: dict,
) -> None:
    with pytest.raises(ValueError):
        StockfishConfig(**overrides)


def test_default_configuration() -> None:
    config = StockfishConfig()

    assert config.depth == 12
    assert config.threads == 1
    assert config.hash_mb == 32


# ============================================================
# Lifecycle Tests
# ============================================================

def test_missing_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        shutil,
        "which",
        lambda _: None,
    )

    service = StockfishService(
        StockfishConfig(
            executable="nonexistent_stockfish_binary_12345"
        )
    )

    with pytest.raises(StockfishUnavailable):
        service.start()


def test_engine_starts_and_configures(
    fake_engine: FakeUCIEngine,
) -> None:
    service = StockfishService(
        StockfishConfig(
            depth=10,
            threads=2,
            hash_mb=64,
        )
    )

    service.start()
    service.start()

    assert fake_engine.configured_options == {
        "Threads": 2,
        "Hash": 64,
    }

    service.close()
    service.close()

    assert fake_engine.quit_calls == 1


def test_context_manager_releases_engine(
    fake_engine: FakeUCIEngine,
) -> None:
    with StockfishService() as service:
        assert service._engine is fake_engine

    assert fake_engine.quit_calls == 1


def test_analysis_requires_running_engine() -> None:
    service = StockfishService()

    with pytest.raises(StockfishUnavailable):
        service.analyze_position(chess.Board())


# ============================================================
# Position Evaluation Tests
# ============================================================

def test_white_centipawn_evaluation(
    fake_engine: FakeUCIEngine,
) -> None:
    fake_engine.responses.append(
        cp_info(
            85,
            pv=("e2e4", "e7e5"),
        )
    )

    with StockfishService() as service:
        result = service.analyze_position(
            chess.Board(),
            perspective=chess.WHITE,
        )

    assert result.perspective == "white"
    assert result.centipawns == 85
    assert result.mate_in is None

    assert result.best_move_uci == "e2e4"

    assert result.principal_variation_uci == (
        "e2e4",
        "e7e5",
    )

    assert result.depth == 12
    assert result.terminal is False

    assert len(fake_engine.requests) == 1

    assert fake_engine.limits[0].depth == 12


def test_black_perspective_reverses_score(
    fake_engine: FakeUCIEngine,
) -> None:
    fake_engine.responses.append(
        cp_info(85)
    )

    with StockfishService() as service:
        result = service.analyze_position(
            chess.Board(),
            perspective=chess.BLACK,
        )

    assert result.perspective == "black"
    assert result.centipawns == -85


def test_default_perspective_is_side_to_move(
    fake_engine: FakeUCIEngine,
) -> None:
    fake_engine.responses.append(
        cp_info(
            45,
            pv=("e7e5",),
        )
    )

    board = chess.Board()
    board.push_uci("e2e4")

    with StockfishService() as service:
        result = service.analyze_position(board)

    assert result.perspective == "black"
    assert result.centipawns == -45
    assert result.best_move_uci == "e7e5"


def test_mate_evaluation_is_not_centipawns(
    fake_engine: FakeUCIEngine,
) -> None:
    fake_engine.responses.append(
        mate_info(3)
    )

    with StockfishService() as service:
        result = service.analyze_position(
            chess.Board(),
            perspective=chess.WHITE,
        )

    assert result.centipawns is None
    assert result.mate_in == 3
    assert result.mate_winner == "white"


def test_missing_engine_score_is_rejected(
    fake_engine: FakeUCIEngine,
) -> None:
    fake_engine.responses.append({
        "depth": 12,
        "pv": [],
    })

    with StockfishService() as service:
        with pytest.raises(StockfishAnalysisError):
            service.analyze_position(chess.Board())


# ============================================================
# Input Validation Tests
# ============================================================

def test_invalid_fen_is_rejected(
    fake_engine: FakeUCIEngine,
) -> None:
    with StockfishService() as service:
        with pytest.raises(InvalidChessPosition):
            service.analyze_position(
                "not-a-valid-fen"
            )

    assert fake_engine.requests == []


def test_illegal_move_is_rejected(
    fake_engine: FakeUCIEngine,
) -> None:
    with StockfishService() as service:
        with pytest.raises(InvalidChessPosition):
            service.analyze_move(
                chess.Board(),
                "e2e5",
            )

    assert fake_engine.requests == []


# ============================================================
# Centipawn Loss Tests
# ============================================================

def test_move_centipawn_loss(
    fake_engine: FakeUCIEngine,
) -> None:
    # White's best available position: +0.60
    fake_engine.responses.append(
        cp_info(
            60,
            pv=("e2e4",),
        )
    )

    # After White plays d4: -1.40
    fake_engine.responses.append(
        cp_info(
            -140,
            pv=("d7d5",),
        )
    )

    original_board = chess.Board()
    original_fen = original_board.fen()

    with StockfishService() as service:
        result = service.analyze_move(
            original_board,
            "d2d4",
        )

    assert result.move_uci == "d2d4"
    assert result.move_san == "d4"
    assert result.mover == "white"

    assert result.best_move_uci == "e2e4"
    assert result.played_best_move is False

    assert result.before.centipawns == 60
    assert result.after.centipawns == -140

    assert result.centipawn_loss == 200

    # Analysis must never mutate the caller's board.
    assert original_board.fen() == original_fen

    assert len(fake_engine.requests) == 2


def test_centipawn_loss_is_never_negative(
    fake_engine: FakeUCIEngine,
) -> None:
    fake_engine.responses.extend([
        cp_info(20, pv=("e2e4",)),
        cp_info(35, pv=("e7e5",)),
    ])

    with StockfishService() as service:
        result = service.analyze_move(
            chess.Board(),
            "e2e4",
        )

    assert result.centipawn_loss == 0
    assert result.played_best_move is True


def test_mate_positions_have_no_centipawn_loss(
    fake_engine: FakeUCIEngine,
) -> None:
    fake_engine.responses.extend([
        mate_info(3, pv=("e2e4",)),
        cp_info(35, pv=("e7e5",)),
    ])

    with StockfishService() as service:
        result = service.analyze_move(
            chess.Board(),
            "e2e4",
        )

    assert result.before.mate_in == 3
    assert result.centipawn_loss is None


# ============================================================
# Terminal Position Tests
# ============================================================

def test_checkmate_does_not_call_engine(
    fake_engine: FakeUCIEngine,
) -> None:
    board = chess.Board()

    for move in (
        "f3",
        "e5",
        "g4",
        "Qh4#",
    ):
        board.push_san(move)

    assert board.is_checkmate()

    with StockfishService() as service:
        result = service.analyze_position(
            board,
            perspective=chess.WHITE,
        )

    assert result.terminal is True
    assert result.centipawns is None
    assert result.mate_in == 0
    assert result.mate_winner == "black"

    assert result.best_move_uci is None
    assert fake_engine.requests == []


def test_drawn_position_does_not_call_engine(
    fake_engine: FakeUCIEngine,
) -> None:
    board = chess.Board(
        "7k/8/8/8/8/8/7K/8 w - - 0 1"
    )

    assert board.is_insufficient_material()

    with StockfishService() as service:
        result = service.analyze_position(board)

    assert result.terminal is True
    assert result.centipawns == 0
    assert result.mate_in is None

    assert fake_engine.requests == []


# ============================================================
# Engine Failure Handling
# ============================================================

def test_engine_failure_is_sanitized(
    fake_engine: FakeUCIEngine,
) -> None:
    fake_engine.failure = RuntimeError(
        "internal engine process details"
    )

    with StockfishService() as service:
        with pytest.raises(
            StockfishAnalysisError,
            match="could not analyze",
        ):
            service.analyze_position(chess.Board())


# ============================================================
# End of Stockfish Service Unit Tests
# ============================================================
