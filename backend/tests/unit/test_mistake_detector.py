
"""
ChessDNA AI — Mistake Detector Tests
===================================

Tests:
- Complete game analysis
- One evaluation per position
- White/Black score normalization
- Centipawn-loss calculations
- Classification threshold boundaries
- Best move identification
- Evaluation improvements
- Missed forced mates
- Newly allowed forced mates
- Checkmate delivery
- Unscored mate evaluations
- Individual player statistics
- Corrupted PGN history rejection
- Move limits
- Engine failures
- Original game preservation

No real Stockfish process or database is required.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import chess
import pytest

from app.services.chess_engine import (
    PositionEvaluation,
    StockfishAnalysisError,
)
from app.services.mistake_detector import (
    MistakeDetectionError,
    MistakeDetector,
    MistakeThresholds,
    evaluation_for_color,
)
from app.services.pgn_parser import parse_pgn


# ============================================================
# Sample PGN
# ============================================================

SAMPLE_PGN = """
[Event "Mistake Detector Test"]
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""


# ============================================================
# Fake Engine Responses
# ============================================================

@dataclass(frozen=True)
class EngineReply:
    """One deterministic engine response."""

    cp: int | None
    mate: int | None = None
    mate_winner: str | None = None
    best: str | None = None


class FakeAnalysisEngine:
    """
    Deterministic replacement for StockfishService.

    Every call consumes one queued reply.
    """

    def __init__(
        self,
        replies: list[EngineReply],
    ) -> None:
        self.replies = list(replies)
        self.positions: list[str] = []
        self.perspectives: list[chess.Color] = []

        self.fail_at: int | None = None

    def analyze_position(
        self,
        board: chess.Board,
        *,
        perspective: chess.Color,
    ) -> PositionEvaluation:
        index = len(self.positions)

        if self.fail_at == index:
            raise StockfishAnalysisError(
                "Simulated engine failure."
            )

        if not self.replies:
            raise AssertionError(
                "Unexpected additional engine search."
            )

        reply = self.replies.pop(0)

        self.positions.append(board.fen())
        self.perspectives.append(perspective)

        return PositionEvaluation(
            fen=board.fen(),
            perspective="white",
            centipawns=reply.cp,
            mate_in=reply.mate,
            mate_winner=reply.mate_winner,
            best_move_uci=reply.best,
            principal_variation_uci=(
                (reply.best,)
                if reply.best
                else ()
            ),
            depth=10,
            terminal=board.is_game_over(
                claim_draw=False
            ),
        )


# ============================================================
# Helpers
# ============================================================

def standard_game():
    return parse_pgn(SAMPLE_PGN)[0]


def engine_with_scores(
    *scores: int,
) -> FakeAnalysisEngine:
    return FakeAnalysisEngine([
        EngineReply(cp=score)
        for score in scores
    ])


def analyze_with_scores(
    *scores: int,
):
    engine = engine_with_scores(*scores)

    report = MistakeDetector(
        engine
    ).analyze_game(
        standard_game()
    )

    return report, engine


# ============================================================
# Complete Game Analysis
# ============================================================

def test_complete_four_ply_analysis() -> None:
    report, _ = analyze_with_scores(
        40,
        -20,
        30,
        -120,
        50,
    )

    assert report.total_plies == 4
    assert report.positions_evaluated == 5
    assert len(report.moves) == 4

    assert [
        item.move_san
        for item in report.moves
    ] == [
        "e4",
        "e5",
        "Nf3",
        "Nc6",
    ]

    assert [
        item.classification
        for item in report.moves
    ] == [
        "inaccuracy",
        "inaccuracy",
        "mistake",
        "mistake",
    ]

    assert [
        item.centipawn_loss
        for item in report.moves
    ] == [
        60,
        50,
        150,
        170,
    ]


def test_one_engine_search_per_position() -> None:
    report, engine = analyze_with_scores(
        10,
        5,
        10,
        5,
        10,
    )

    assert len(engine.positions) == 5
    assert report.positions_evaluated == 5

    assert all(
        perspective == chess.WHITE
        for perspective in engine.perspectives
    )


def test_player_statistics() -> None:
    report, _ = analyze_with_scores(
        40,
        -20,
        30,
        -120,
        50,
    )

    assert report.white.total_moves == 2
    assert report.black.total_moves == 2

    assert report.white.scored_moves == 2
    assert report.black.scored_moves == 2

    assert report.white.average_centipawn_loss == 105
    assert report.black.average_centipawn_loss == 110

    assert report.white.inaccuracies == 1
    assert report.white.mistakes == 1

    assert report.black.inaccuracies == 1
    assert report.black.mistakes == 1


def test_original_game_is_not_modified() -> None:
    game = standard_game()

    original_moves = game.moves_uci
    original_positions = game.positions_fen

    engine = engine_with_scores(
        0, 0, 0, 0, 0
    )

    MistakeDetector(engine).analyze_game(game)

    assert game.moves_uci == original_moves
    assert game.positions_fen == original_positions


# ============================================================
# White/Black Perspective
# ============================================================

def test_black_evaluation_is_reversed() -> None:
    report, _ = analyze_with_scores(
        0,
        0,
        100,
        0,
        0,
    )

    black_move = report.moves[1]

    assert black_move.mover == "black"

    assert black_move.evaluation_before.centipawns == 0
    assert black_move.evaluation_after.centipawns == -100

    assert black_move.centipawn_loss == 100
    assert black_move.classification == "mistake"


def test_mate_distance_changes_with_perspective() -> None:
    evaluation = PositionEvaluation(
        fen=chess.STARTING_FEN,
        perspective="white",
        centipawns=None,
        mate_in=3,
        mate_winner="white",
        best_move_uci="e2e4",
        principal_variation_uci=("e2e4",),
        depth=10,
        terminal=False,
    )

    black_view = evaluation_for_color(
        evaluation,
        chess.BLACK,
    )

    assert black_view.perspective == "black"
    assert black_view.mate_in == -3
    assert black_view.mate_winner == "white"

    assert evaluation.mate_in == 3


# ============================================================
# Best Moves and Improvements
# ============================================================

def test_stockfish_best_move_classification() -> None:
    engine = FakeAnalysisEngine([
        EngineReply(cp=20, best="e2e4"),
        EngineReply(cp=18),
        EngineReply(cp=15),
        EngineReply(cp=10),
        EngineReply(cp=5),
    ])

    report = MistakeDetector(
        engine
    ).analyze_game(
        standard_game()
    )

    first = report.moves[0]

    assert first.classification == "best"
    assert first.played_best_move is True
    assert first.best_move_uci == "e2e4"


def test_evaluation_improvement_has_zero_loss() -> None:
    report, _ = analyze_with_scores(
        0,
        30,
        30,
        30,
        30,
    )

    first = report.moves[0]

    assert first.centipawn_loss == 0
    assert first.classification == "good"


# ============================================================
# Threshold Boundaries
# ============================================================

@pytest.mark.parametrize(
    "loss,expected",
    [
        (49, "good"),
        (50, "inaccuracy"),
        (99, "inaccuracy"),
        (100, "mistake"),
        (199, "mistake"),
        (200, "blunder"),
    ],
)
def test_centipawn_threshold_boundaries(
    loss: int,
    expected: str,
) -> None:
    report, _ = analyze_with_scores(
        0,
        -loss,
        0,
        0,
        0,
    )

    assert report.moves[0].centipawn_loss == loss
    assert report.moves[0].classification == expected


def test_custom_thresholds() -> None:
    engine = engine_with_scores(
        0,
        -60,
        0,
        0,
        0,
    )

    detector = MistakeDetector(
        engine,
        thresholds=MistakeThresholds(
            inaccuracy_cp=20,
            mistake_cp=50,
            blunder_cp=100,
        ),
    )

    report = detector.analyze_game(
        standard_game()
    )

    assert report.moves[0].classification == "mistake"


# ============================================================
# Forced Mate Cases
# ============================================================

def test_missed_forced_mate_is_blunder() -> None:
    engine = FakeAnalysisEngine([
        EngineReply(
            cp=None,
            mate=3,
            mate_winner="white",
        ),
        EngineReply(cp=0),
        EngineReply(cp=0),
        EngineReply(cp=0),
        EngineReply(cp=0),
    ])

    report = MistakeDetector(
        engine
    ).analyze_game(
        standard_game()
    )

    first = report.moves[0]

    assert first.classification == "blunder"
    assert first.centipawn_loss is None
    assert "forced" in first.explanation


def test_allowing_new_forced_mate_is_blunder() -> None:
    engine = FakeAnalysisEngine([
        EngineReply(cp=0),
        EngineReply(
            cp=None,
            mate=-2,
            mate_winner="black",
        ),
        EngineReply(cp=0),
        EngineReply(cp=0),
        EngineReply(cp=0),
    ])

    report = MistakeDetector(
        engine
    ).analyze_game(
        standard_game()
    )

    assert report.moves[0].classification == "blunder"
    assert report.moves[0].centipawn_loss is None


def test_existing_mate_sequence_can_be_unscored() -> None:
    engine = FakeAnalysisEngine([
        EngineReply(
            cp=None,
            mate=3,
            mate_winner="white",
        )
        for _ in range(5)
    ])

    report = MistakeDetector(
        engine
    ).analyze_game(
        standard_game()
    )

    assert all(
        move.classification == "unscored"
        for move in report.moves
    )

    assert report.white.average_centipawn_loss is None
    assert report.black.average_centipawn_loss is None

    assert report.white.unscored_moves == 2
    assert report.black.unscored_moves == 2


def test_delivered_checkmate_is_best() -> None:
    game = parse_pgn(
        """
[White "Alice"]
[Black "Bob"]
[Result "0-1"]

1. f3 e5 2. g4 Qh4# 0-1
"""
    )[0]

    engine = FakeAnalysisEngine([
        EngineReply(cp=0),
        EngineReply(cp=0),
        EngineReply(cp=0),
        EngineReply(
            cp=None,
            mate=-1,
            mate_winner="black",
        ),
        EngineReply(
            cp=None,
            mate=0,
            mate_winner="black",
        ),
    ])

    report = MistakeDetector(
        engine
    ).analyze_game(game)

    final_move = report.moves[-1]

    assert final_move.move_san == "Qh4#"
    assert final_move.mover == "black"
    assert final_move.classification == "best"
    assert final_move.evaluation_after.terminal is True


# ============================================================
# Configuration Validation
# ============================================================

@pytest.mark.parametrize(
    "values",
    [
        (0, 100, 200),
        (50, 50, 200),
        (50, 100, 100),
        (50, 100, 10001),
        (True, 100, 200),
    ],
)
def test_invalid_threshold_configuration(
    values: tuple,
) -> None:
    with pytest.raises(ValueError):
        MistakeThresholds(
            inaccuracy_cp=values[0],
            mistake_cp=values[1],
            blunder_cp=values[2],
        )


@pytest.mark.parametrize(
    "max_plies",
    [
        0,
        -1,
        1001,
        True,
    ],
)
def test_invalid_move_limit(max_plies) -> None:
    with pytest.raises(ValueError):
        MistakeDetector(
            engine_with_scores(),
            max_plies=max_plies,
        )


# ============================================================
# Game Integrity Validation
# ============================================================

def test_corrupted_position_history_is_rejected() -> None:
    game = standard_game()

    corrupted = replace(
        game,
        positions_fen=(
            "not-a-valid-fen",
            *game.positions_fen[1:],
        ),
    )

    engine = engine_with_scores(
        0, 0, 0, 0, 0
    )

    with pytest.raises(MistakeDetectionError):
        MistakeDetector(
            engine
        ).analyze_game(corrupted)

    assert engine.positions == []


def test_corrupted_moves_are_rejected() -> None:
    game = standard_game()

    corrupted = replace(
        game,
        moves_uci=(
            "e2e5",
            *game.moves_uci[1:],
        ),
    )

    engine = engine_with_scores(
        0, 0, 0, 0, 0
    )

    with pytest.raises(MistakeDetectionError):
        MistakeDetector(
            engine
        ).analyze_game(corrupted)

    assert engine.positions == []


def test_game_exceeding_move_limit_is_rejected() -> None:
    engine = engine_with_scores(
        0, 0, 0, 0, 0
    )

    detector = MistakeDetector(
        engine,
        max_plies=3,
    )

    with pytest.raises(MistakeDetectionError):
        detector.analyze_game(
            standard_game()
        )

    assert engine.positions == []


# ============================================================
# Engine Failure Handling
# ============================================================

def test_engine_failure_propagates() -> None:
    engine = engine_with_scores(
        0, 0, 0, 0, 0
    )

    engine.fail_at = 2

    with pytest.raises(StockfishAnalysisError):
        MistakeDetector(
            engine
        ).analyze_game(
            standard_game()
        )

    assert len(engine.positions) == 2


def test_wrong_engine_position_is_rejected() -> None:
    class IncorrectEngine:
        def analyze_position(
            self,
            board,
            *,
            perspective,
        ):
            return PositionEvaluation(
                fen="incorrect-fen",
                perspective="white",
                centipawns=0,
                mate_in=None,
                mate_winner=None,
                best_move_uci=None,
                principal_variation_uci=(),
                depth=10,
                terminal=False,
            )

    with pytest.raises(MistakeDetectionError):
        MistakeDetector(
            IncorrectEngine()
        ).analyze_game(
            standard_game()
        )


# ============================================================
# End of Mistake Detector Tests
# ============================================================
