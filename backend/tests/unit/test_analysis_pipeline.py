
"""
ChessDNA AI — Integrated Analysis Pipeline Tests
================================================

Tests:
- Full PGN-to-analysis execution
- Multiple chess games
- White and Black player identification
- Case-insensitive player matching
- Centipawn-loss classification
- Position feature alignment
- Recurring weakness detection
- JSON-compatible storage payloads
- Duplicate-game rejection
- Analysis resource budgets
- Invalid game-history rejection
- Pre-analysis batch validation
- Engine failure propagation
- Deterministic results

No real Stockfish subprocess or PostgreSQL connection.
"""

from __future__ import annotations

import json
from dataclasses import replace

import chess
import pytest

from app.services.analysis_pipeline import (
    AnalysisBudgetError,
    AnalysisPipelineConfig,
    AnalysisPipelineError,
    ChessAnalysisPipeline,
    PlayerIdentificationError,
    normalize_player_name,
)
from app.services.chess_engine import (
    PositionEvaluation,
    StockfishAnalysisError,
)
from app.services.pattern_clustering import (
    PatternClusteringConfig,
)
from app.services.pgn_parser import (
    PGNLimitError,
    parse_pgn,
)


# ============================================================
# PGN Factory
# ============================================================


def make_pgn(
    number: int,
    *,
    white: str = "Student",
    black: str = "Opponent",
    moves: str = "1. e4 e5 2. Nf3 Nc6 *",
) -> str:
    """
    Generate a legal PGN game with a distinct fingerprint.

    Custom moves allow tests to create genuinely
    different chess decision contexts.
    """

    return f'''
[Event "Pipeline Game {number}"]
[White "{white}"]
[Black "{black}"]
[Result "*"]

{moves}
'''



# ============================================================
# Fake Stockfish Engine
# ============================================================

class FakeEngine:
    """
    Deterministic chess engine.

    Returns queued White-perspective centipawn scores.
    """

    def __init__(
        self,
        scores: list[int],
        *,
        fail_at: int | None = None,
    ) -> None:
        self.scores = list(scores)
        self.calls: list[str] = []
        self.fail_at = fail_at

    def analyze_position(
        self,
        position,
        *,
        perspective=None,
    ) -> PositionEvaluation:
        index = len(self.calls)

        if self.fail_at == index:
            raise StockfishAnalysisError(
                "Simulated engine failure."
            )

        if index >= len(self.scores):
            raise AssertionError(
                "Unexpected additional engine evaluation."
            )

        if perspective != chess.WHITE:
            raise AssertionError(
                "Pipeline must request White-perspective "
                "position evaluations."
            )

        board = (
            position
            if isinstance(position, chess.Board)
            else chess.Board(position)
        )

        self.calls.append(board.fen())

        return PositionEvaluation(
            fen=board.fen(),
            perspective="white",
            centipawns=self.scores[index],
            mate_in=None,
            mate_winner=None,
            best_move_uci=None,
            principal_variation_uci=(),
            depth=10,
            terminal=board.is_game_over(
                claim_draw=False
            ),
        )


# ============================================================
# Test Configuration
# ============================================================

def make_test_config(
    **overrides,
) -> AnalysisPipelineConfig:
    """
    Small deterministic clustering configuration.

    This keeps tests fast while preserving the real
    clustering and evidence-filtering implementation.
    """

    options = {
        "max_games": 20,
        "max_plies_per_game": 20,
        "max_total_positions": 100,
        "pattern_config": PatternClusteringConfig(
            n_clusters=2,
            min_positions=6,
            min_distinct_games=3,
            min_mistakes=3,
            min_risk_lift=0.12,
            prior_strength=6,
            random_state=42,
        ),
    }

    options.update(overrides)

    return AnalysisPipelineConfig(**options)


def build_pipeline(
    scores: list[int],
    *,
    config: AnalysisPipelineConfig | None = None,
    fail_at: int | None = None,
) -> tuple[ChessAnalysisPipeline, FakeEngine]:
    engine = FakeEngine(
        scores,
        fail_at=fail_at,
    )

    pipeline = ChessAnalysisPipeline(
        engine,
        config=config or make_test_config(),
    )

    return pipeline, engine


def white_scores(
    *,
    first_move_loss: int = 250,
) -> list[int]:
    """
    Five evaluations for a four-ply game.

    White's first move loses evaluation.
    White's second move loses none.
    """

    return [
        0,
        -first_move_loss,
        0,
        0,
        0,
    ]


def black_scores(
    *,
    first_move_loss: int = 250,
) -> list[int]:
    """
    Black's first move loses evaluation.

    Black's second move loses none.
    """

    return [
        0,
        0,
        first_move_loss,
        0,
        0,
    ]


# ============================================================
# Single Game Analysis
# ============================================================

def test_analyze_single_pgn_game() -> None:
    pipeline, engine = build_pipeline(
        white_scores()
    )

    result = pipeline.analyze_pgn(
        make_pgn(1),
        player_name="Student",
    )

    assert result.player_name == "student"

    assert len(result.games) == 1
    assert result.total_plies == 4
    assert result.total_positions_evaluated == 5

    analyzed = result.games[0]

    assert analyzed.player_color == "white"
    assert analyzed.mistake_report.total_plies == 4

    assert analyzed.mistake_report.moves[
        0
    ].classification == "blunder"

    assert analyzed.mistake_report.moves[
        0
    ].centipawn_loss == 250

    assert len(analyzed.position_features) == 5
    assert len(engine.calls) == 5


def test_pipeline_reuses_position_evaluations() -> None:
    pipeline, engine = build_pipeline(
        white_scores()
    )

    result = pipeline.analyze_pgn(
        make_pgn(2),
        player_name="Student",
    )

    # Four moves require five evaluations, not eight.
    assert len(engine.calls) == 5

    assert (
        result.games[0].mistake_report.positions_evaluated
        == 5
    )


def test_black_player_analysis() -> None:
    pipeline, _ = build_pipeline(
        black_scores()
    )

    result = pipeline.analyze_pgn(
        make_pgn(
            3,
            white="Opponent",
            black="Student",
        ),
        player_name="Student",
    )

    analyzed = result.games[0]

    assert analyzed.player_color == "black"

    black_moves = [
        move
        for move in analyzed.mistake_report.moves
        if move.mover == "black"
    ]

    assert len(black_moves) == 2

    assert black_moves[0].classification == "blunder"
    assert black_moves[0].centipawn_loss == 250

    assert result.fingerprint.mistake_count == 1


def test_player_name_is_case_insensitive() -> None:
    pipeline, _ = build_pipeline(
        white_scores()
    )

    result = pipeline.analyze_pgn(
        make_pgn(
            4,
            white="Chess_Student",
        ),
        player_name="  CHESS_student  ",
    )

    assert result.player_name == "chess_student"
    assert result.games[0].player_color == "white"


# ============================================================
# Multiple Games
# ============================================================

def test_analyze_multiple_games() -> None:
    content = "\n\n".join([
        make_pgn(10),
        make_pgn(11),
    ])

    pipeline, engine = build_pipeline(
        white_scores() * 2
    )

    result = pipeline.analyze_pgn(
        content,
        player_name="Student",
    )

    assert len(result.games) == 2
    assert result.total_plies == 8
    assert result.total_positions_evaluated == 10
    assert len(engine.calls) == 10


def test_mixed_white_and_black_games() -> None:
    content = "\n\n".join([
        make_pgn(12),
        make_pgn(
            13,
            white="Opponent",
            black="Student",
        ),
    ])

    pipeline, engine = build_pipeline(
        white_scores() + black_scores()
    )

    result = pipeline.analyze_pgn(
        content,
        player_name="Student",
    )

    assert [
        game.player_color
        for game in result.games
    ] == [
        "white",
        "black",
    ]

    assert result.fingerprint.mistake_count == 2
    assert len(engine.calls) == 10


def test_fingerprint_discovers_recurring_loss() -> None:
    """
    Twelve games create two distinct decision contexts.

    First White decision:
        Starting position, no available captures.
        Synthetic engine evaluation marks a blunder.

    Second White decision:
        A legal pawn capture is available.
        Synthetic engine evaluation marks a good move.

    The clustering algorithm must identify the
    elevated-risk context using position features.
    """

    content = "\n\n".join(
        make_pgn(
            index,
            moves="1. e4 d5 2. exd5 Nf6 *",
        )
        for index in range(100, 112)
    )

    scores = white_scores() * 12

    pipeline, engine = build_pipeline(
        scores
    )

    result = pipeline.analyze_pgn(
        content,
        player_name="Student",
    )

    fingerprint = result.fingerprint

    assert len(result.games) == 12
    assert len(engine.calls) == 60

    assert fingerprint.evaluated_opportunities == 24
    assert fingerprint.mistake_count == 12
    assert fingerprint.baseline_mistake_rate == 0.5

    assert fingerprint.status == "patterns_detected"
    assert len(fingerprint.patterns) >= 1

    first = fingerprint.patterns[0]

    assert first.opportunities >= 6
    assert first.mistakes >= 3
    assert first.distinct_games >= 3
    assert first.risk_lift >= 0.12



def test_no_mistakes_yields_no_elevated_risk() -> None:
    content = "\n\n".join(
        make_pgn(index)
        for index in range(120, 132)
    )

    pipeline, _ = build_pipeline(
        white_scores(first_move_loss=0) * 12
    )

    result = pipeline.analyze_pgn(
        content,
        player_name="Student",
    )

    assert result.fingerprint.mistake_count == 0
    assert result.fingerprint.status == "no_elevated_risk"
    assert result.fingerprint.patterns == ()


# ============================================================
# Storage Payload
# ============================================================

def test_storage_payload_is_json_serializable() -> None:
    pipeline, _ = build_pipeline(
        white_scores()
    )

    result = pipeline.analyze_pgn(
        make_pgn(20),
        player_name="Student",
    )

    payload = result.to_storage_payload()

    encoded = json.dumps(
        payload,
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded["schema_version"] == (
        "chessdna.analysis.v1"
    )

    assert decoded["player_name"] == "student"

    assert decoded["summary"]["analyzed_games"] == 1
    assert decoded["summary"]["total_plies"] == 4

    assert len(decoded["games"]) == 1
    assert len(decoded["games"][0]["moves"]) == 4


def test_storage_payload_contains_position_features() -> None:
    pipeline, _ = build_pipeline(
        white_scores()
    )

    result = pipeline.analyze_pgn(
        make_pgn(21),
        player_name="Student",
    )

    payload = result.to_storage_payload()

    first_move = payload["games"][0]["moves"][0]

    features = first_move["position_features"]

    assert features["white_to_move"] == 1
    assert features["phase_opening"] == 1
    assert features["material_balance_cp"] == 0

    assert first_move["classification"] == "blunder"
    assert first_move["centipawn_loss"] == 250


def test_payload_omits_database_credentials() -> None:
    pipeline, _ = build_pipeline(
        white_scores()
    )

    result = pipeline.analyze_pgn(
        make_pgn(22),
        player_name="Student",
    )

    serialized = json.dumps(
        result.to_storage_payload()
    )

    assert "database_url" not in serialized
    assert "access_token" not in serialized
    assert "service_role" not in serialized


# ============================================================
# Player Identification
# ============================================================

def test_missing_target_player_rejected() -> None:
    pipeline, engine = build_pipeline(
        white_scores()
    )

    with pytest.raises(PlayerIdentificationError):
        pipeline.analyze_pgn(
            make_pgn(30),
            player_name="Unknown_Player",
        )

    assert engine.calls == []


def test_ambiguous_player_rejected() -> None:
    pipeline, engine = build_pipeline(
        white_scores()
    )

    with pytest.raises(PlayerIdentificationError):
        pipeline.analyze_pgn(
            make_pgn(
                31,
                white="Student",
                black="Student",
            ),
            player_name="Student",
        )

    assert engine.calls == []


@pytest.mark.parametrize(
    "name",
    [
        "",
        "   ",
        123,
        "a" * 101,
    ],
)
def test_invalid_player_name_rejected(name) -> None:
    with pytest.raises(PlayerIdentificationError):
        normalize_player_name(name)


# ============================================================
# Input and Resource Limits
# ============================================================

def test_empty_game_batch_rejected() -> None:
    pipeline, engine = build_pipeline([])

    with pytest.raises(AnalysisPipelineError):
        pipeline.analyze_games(
            [],
            player_name="Student",
        )

    assert engine.calls == []


def test_duplicate_game_rejected_before_analysis() -> None:
    game = parse_pgn(
        make_pgn(40)
    )[0]

    pipeline, engine = build_pipeline([])

    with pytest.raises(AnalysisPipelineError):
        pipeline.analyze_games(
            [game, game],
            player_name="Student",
        )

    assert engine.calls == []


def test_game_count_limit() -> None:
    pipeline, engine = build_pipeline(
        [],
        config=make_test_config(
            max_games=1
        ),
    )

    with pytest.raises(PGNLimitError):
        pipeline.analyze_pgn(
            make_pgn(41)
            + "\n\n"
            + make_pgn(42),
            player_name="Student",
        )

    assert engine.calls == []


def test_position_budget_limit() -> None:
    pipeline, engine = build_pipeline(
        [],
        config=make_test_config(
            max_total_positions=4
        ),
    )

    with pytest.raises(AnalysisBudgetError):
        pipeline.analyze_pgn(
            make_pgn(43),
            player_name="Student",
        )

    assert engine.calls == []


def test_per_game_move_limit() -> None:
    pipeline, engine = build_pipeline(
        [],
        config=make_test_config(
            max_plies_per_game=3
        ),
    )

    with pytest.raises(PGNLimitError):
        pipeline.analyze_pgn(
            make_pgn(44),
            player_name="Student",
        )

    assert engine.calls == []


def test_second_game_invalid_prevents_all_analysis() -> None:
    """
    A bad second game must be rejected before Stockfish
    analyzes the otherwise valid first game.
    """

    content = (
        make_pgn(45)
        + "\n\n"
        + make_pgn(
            46,
            white="Other_White",
            black="Other_Black",
        )
    )

    pipeline, engine = build_pipeline(
        white_scores() * 2
    )

    with pytest.raises(PlayerIdentificationError):
        pipeline.analyze_pgn(
            content,
            player_name="Student",
        )

    assert engine.calls == []


def test_corrupted_position_history_rejected() -> None:
    game = parse_pgn(
        make_pgn(47)
    )[0]

    corrupted = replace(
        game,
        positions_fen=(
            game.positions_fen[0],
            "invalid-fen",
            *game.positions_fen[2:],
        ),
    )

    pipeline, engine = build_pipeline([])

    with pytest.raises(AnalysisPipelineError):
        pipeline.analyze_games(
            [corrupted],
            player_name="Student",
        )

    assert engine.calls == []


# ============================================================
# Failure Propagation
# ============================================================

def test_engine_failure_stops_analysis() -> None:
    pipeline, engine = build_pipeline(
        white_scores(),
        fail_at=2,
    )

    with pytest.raises(StockfishAnalysisError):
        pipeline.analyze_pgn(
            make_pgn(50),
            player_name="Student",
        )

    assert len(engine.calls) == 2


# ============================================================
# Configuration
# ============================================================

@pytest.mark.parametrize(
    "overrides",
    [
        {"max_games": 0},
        {"max_games": True},
        {"max_plies_per_game": 0},
        {"max_total_positions": 1},
        {"max_pgn_bytes": 0},
    ],
)
def test_invalid_pipeline_configuration(
    overrides: dict,
) -> None:
    with pytest.raises(ValueError):
        AnalysisPipelineConfig(**overrides)


# ============================================================
# End of Analysis Pipeline Tests
# ============================================================
