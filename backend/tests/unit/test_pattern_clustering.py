
"""
ChessDNA AI — Decision Fingerprint Tests
========================================

Tests:
- Player-relative feature encoding
- White and Black perspective handling
- Matching moves to position snapshots
- Mistake and blunder counting
- Exclusion of unscored moves
- Deterministic clustering
- Recurring weaknesses across games
- Baseline mistake-rate calculations
- Conservative evidence thresholds
- Sample-size and game-count requirements
- Wilson uncertainty bounds
- Mixed-color game collections
- Duplicate-game rejection
- Corrupted input rejection
- Observation limits
- Configuration validation

Uses real python-chess PGN and position extraction.

All mistake labels are synthetic test data.
No Stockfish process or database is required.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from app.services.chess_engine import (
    PositionEvaluation,
)
from app.services.mistake_detector import (
    GameMistakeReport,
    MoveAssessment,
    build_player_stats,
)
from app.services.pattern_clustering import (
    GamePatternInput,
    PatternClusterer,
    PatternClusteringConfig,
    PatternClusteringError,
    encode_decision_context,
    extract_observations,
    wilson_lower_bound,
)
from app.services.pgn_parser import parse_pgn
from app.services.position_features import (
    extract_game_position_features,
)


# ============================================================
# Synthetic Game Factory
# ============================================================

def make_input(
    number: int,
    *,
    player_color: str = "white",
    high_failure: bool = True,
    low_failure: bool = False,
    unscored: bool = False,
    opponent_failure: bool = False,
) -> GamePatternInput:
    """
    Construct one complete, internally consistent
    game-analysis input.

    The selected player gets two opportunities:
        First own move: high-risk context
        Second own move: low-risk context

    High-risk positions have synthetic king exposure,
    undefended pieces, and middlegame features.

    Low-risk positions have opening-like features.

    This creates two clearly separated feature groups
    for deterministic clustering tests.
    """

    pgn = f'''
[Event "Fingerprint Test {number}"]
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
'''

    game = parse_pgn(pgn)[0]

    positions = list(
        extract_game_position_features(game)
    )

    player_indices = [
        index
        for index in range(game.ply_count)
        if positions[index].side_to_move == player_color
    ]

    assert len(player_indices) == 2

    first_index, second_index = player_indices

    high = positions[first_index]

    own_high = (
        high.white
        if player_color == "white"
        else high.black
    )

    modified_own = replace(
        own_high,
        king_zone_attacked_squares=6,
        attacked_undefended_pieces=3,
        pinned_pieces=1,
    )

    if player_color == "white":
        positions[first_index] = replace(
            high,
            game_phase="middlegame",
            in_check=True,
            white=modified_own,
        )
    else:
        positions[first_index] = replace(
            high,
            game_phase="middlegame",
            in_check=True,
            black=modified_own,
        )

    low = positions[second_index]

    own_low = (
        low.white
        if player_color == "white"
        else low.black
    )

    modified_low = replace(
        own_low,
        king_zone_attacked_squares=0,
        attacked_undefended_pieces=0,
        pinned_pieces=0,
    )

    if player_color == "white":
        positions[second_index] = replace(
            low,
            game_phase="opening",
            in_check=False,
            white=modified_low,
        )
    else:
        positions[second_index] = replace(
            low,
            game_phase="opening",
            in_check=False,
            black=modified_low,
        )

    moves = []

    for index, move_uci in enumerate(game.moves_uci):
        before = positions[index]
        after = positions[index + 1]

        mover = before.side_to_move

        own_move = mover == player_color

        if unscored and own_move:
            quality = "unscored"

        elif own_move and index == first_index:
            quality = (
                "blunder" if high_failure else "good"
            )

        elif own_move and index == second_index:
            quality = (
                "mistake" if low_failure else "good"
            )

        elif opponent_failure:
            quality = "blunder"

        else:
            quality = "good"

        cp_loss = {
            "blunder": 250,
            "mistake": 120,
            "good": 10,
            "unscored": None,
        }[quality]

        before_evaluation = PositionEvaluation(
            fen=before.fen,
            perspective="white",
            centipawns=0,
            mate_in=None,
            mate_winner=None,
            best_move_uci=None,
            principal_variation_uci=(),
            depth=10,
            terminal=False,
        )

        after_evaluation = replace(
            before_evaluation,
            fen=after.fen,
        )

        moves.append(
            MoveAssessment(
                ply=index + 1,
                move_number=(index // 2) + 1,
                mover=mover,
                move_uci=move_uci,
                move_san=game.moves_san[index],
                fen_before=before.fen,
                fen_after=after.fen,
                best_move_uci=None,
                played_best_move=None,
                classification=quality,
                centipawn_loss=cp_loss,
                evaluation_before=before_evaluation,
                evaluation_after=after_evaluation,
                explanation="Synthetic test assessment.",
            )
        )

    assessments = tuple(moves)

    report = GameMistakeReport(
        game_sha256=game.pgn_sha256,
        total_plies=game.ply_count,
        positions_evaluated=len(positions),
        white=build_player_stats(
            assessments,
            "white",
        ),
        black=build_player_stats(
            assessments,
            "black",
        ),
        moves=assessments,
    )

    return GamePatternInput(
        report=report,
        positions=tuple(positions),
        player_color=player_color,
    )


# ============================================================
# Configuration
# ============================================================

def test_default_configuration() -> None:
    config = PatternClusteringConfig()

    assert config.n_clusters == 3
    assert config.min_positions == 8
    assert config.min_distinct_games == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_clusters": 0},
        {"n_clusters": 20},
        {"min_positions": 0},
        {"min_distinct_games": 1},
        {"min_mistakes": 0},
        {"max_observations": 0},
        {"min_risk_lift": -0.1},
        {"min_risk_lift": 1.5},
        {"prior_strength": -1},
        {"random_state": -1},
    ],
)
def test_invalid_configuration(
    overrides: dict,
) -> None:
    with pytest.raises(ValueError):
        PatternClusteringConfig(**overrides)


# ============================================================
# Feature Encoding
# ============================================================

def test_white_feature_encoding() -> None:
    item = make_input(1)

    features = item.positions[0]

    vector = encode_decision_context(
        features,
        "white",
    )

    assert len(vector) == 13

    # High-risk context is synthetically middlegame.
    assert vector[1] == 2.0

    assert vector[4] == 2.0
    assert vector[5] == 1.5


def test_black_feature_encoding() -> None:
    item = make_input(
        2,
        player_color="black",
    )

    features = item.positions[1]

    vector = encode_decision_context(
        features,
        "black",
    )

    assert len(vector) == 13

    assert vector[1] == 2.0
    assert vector[4] == 2.0


def test_wrong_player_turn_is_rejected() -> None:
    item = make_input(3)

    with pytest.raises(PatternClusteringError):
        encode_decision_context(
            item.positions[0],
            "black",
        )


# ============================================================
# Observation Extraction
# ============================================================

def test_extracts_only_target_player_moves() -> None:
    item = make_input(
        4,
        opponent_failure=True,
    )

    observations = extract_observations(
        [item]
    )

    assert len(observations) == 2

    assert sum(
        observation.is_failure
        for observation in observations
    ) == 1


def test_unscored_moves_are_excluded() -> None:
    item = make_input(
        5,
        unscored=True,
    )

    observations = extract_observations(
        [item]
    )

    assert observations == ()


def test_duplicate_games_are_rejected() -> None:
    item = make_input(6)

    with pytest.raises(PatternClusteringError):
        extract_observations(
            [item, item]
        )


def test_position_count_mismatch_is_rejected() -> None:
    item = make_input(7)

    corrupted = replace(
        item,
        positions=item.positions[:-1],
    )

    with pytest.raises(PatternClusteringError):
        extract_observations(
            [corrupted]
        )


def test_move_position_mismatch_is_rejected() -> None:
    item = make_input(8)

    altered_move = replace(
        item.report.moves[0],
        fen_before="incorrect-fen",
    )

    altered_report = replace(
        item.report,
        moves=(
            altered_move,
            *item.report.moves[1:],
        ),
    )

    corrupted = replace(
        item,
        report=altered_report,
    )

    with pytest.raises(PatternClusteringError):
        extract_observations(
            [corrupted]
        )


def test_invalid_player_color_is_rejected() -> None:
    item = make_input(9)

    with pytest.raises(PatternClusteringError):
        replace(
            item,
            player_color="green",
        )


def test_observation_limit_is_enforced() -> None:
    items = [
        make_input(index)
        for index in range(10, 16)
    ]

    # 6 games, 2 player moves each = 12 observations.
    with pytest.raises(PatternClusteringError):
        extract_observations(
            items,
            max_observations=10,
        )


# ============================================================
# Confidence Bounds
# ============================================================

def test_wilson_bounds() -> None:
    assert wilson_lower_bound(0, 0) == 0

    assert 0 < wilson_lower_bound(9, 10) < 0.9

    assert (
        wilson_lower_bound(90, 100)
        > wilson_lower_bound(9, 10)
    )


def test_invalid_wilson_counts() -> None:
    with pytest.raises(ValueError):
        wilson_lower_bound(11, 10)


# ============================================================
# Clustering
# ============================================================

def build_repeated_games(
    *,
    total_games: int = 12,
    high_failures: int = 11,
    low_failures: int = 1,
    alternate_colors: bool = False,
) -> list[GamePatternInput]:
    """
    Build synthetic repeated decision contexts.

    Across 12 games, each player has 24 opportunities.

    Default:
        High-risk cluster: 11/12 failures
        Low-risk cluster:   1/12 failures
        Overall baseline: 12/24 = 50%
    """

    games = []

    for index in range(total_games):
        color = (
            "black"
            if alternate_colors and index % 2
            else "white"
        )

        games.append(
            make_input(
                index + 100,
                player_color=color,
                high_failure=(
                    index < high_failures
                ),
                low_failure=(
                    index < low_failures
                ),
            )
        )

    return games


def clustering_config() -> PatternClusteringConfig:
    """Conservative settings for synthetic tests."""

    return PatternClusteringConfig(
        n_clusters=2,
        min_positions=6,
        min_distinct_games=3,
        min_mistakes=3,
        min_risk_lift=0.12,
        prior_strength=6,
        random_state=42,
    )


def test_recurring_king_safety_weakness() -> None:
    report = PatternClusterer(
        clustering_config()
    ).analyze(
        build_repeated_games()
    )

    assert report.status == "patterns_detected"

    assert report.analyzed_games == 12
    assert report.evaluated_opportunities == 24
    assert report.mistake_count == 12
    assert report.baseline_mistake_rate == 0.5

    assert report.clusters_evaluated == 2

    assert len(report.patterns) == 1

    pattern = report.patterns[0]

    assert pattern.pattern_id == "P01"
    assert pattern.label == "King safety under pressure"

    assert pattern.opportunities == 12
    assert pattern.mistakes == 11
    assert pattern.distinct_games == 12

    assert pattern.risk_lift > 0.12
    assert pattern.wilson_lower_bound > 0.5

    assert len(pattern.evidence) == 3

    assert all(
        evidence.classification == "blunder"
        for evidence in pattern.evidence
    )


def test_clustering_is_deterministic() -> None:
    games = build_repeated_games()

    clusterer = PatternClusterer(
        clustering_config()
    )

    first = clusterer.analyze(games)
    second = clusterer.analyze(games)

    assert first == second


def test_mixed_white_and_black_games() -> None:
    report = PatternClusterer(
        clustering_config()
    ).analyze(
        build_repeated_games(
            alternate_colors=True,
        )
    )

    assert report.status == "patterns_detected"
    assert report.evaluated_opportunities == 24

    assert report.patterns[0].label == (
        "King safety under pressure"
    )


def test_no_mistakes_means_no_weakness() -> None:
    report = PatternClusterer(
        clustering_config()
    ).analyze(
        build_repeated_games(
            high_failures=0,
            low_failures=0,
        )
    )

    assert report.status == "no_elevated_risk"
    assert report.mistake_count == 0
    assert report.patterns == ()


def test_balanced_failures_do_not_trigger_pattern() -> None:
    report = PatternClusterer(
        clustering_config()
    ).analyze(
        build_repeated_games(
            high_failures=6,
            low_failures=6,
        )
    )

    assert report.status == "no_elevated_risk"
    assert report.patterns == ()


# ============================================================
# Insufficient Evidence
# ============================================================

def test_empty_input() -> None:
    report = PatternClusterer().analyze([])

    assert report.status == "insufficient_data"
    assert report.evaluated_opportunities == 0
    assert report.patterns == ()


def test_one_game_is_insufficient() -> None:
    report = PatternClusterer(
        clustering_config()
    ).analyze(
        [make_input(500)]
    )

    assert report.status == "insufficient_data"
    assert report.patterns == ()


def test_two_games_are_insufficient() -> None:
    report = PatternClusterer(
        clustering_config()
    ).analyze(
        [
            make_input(501),
            make_input(502),
        ]
    )

    assert report.status == "insufficient_data"


def test_all_unscored_games_are_insufficient() -> None:
    games = [
        make_input(
            600 + index,
            unscored=True,
        )
        for index in range(8)
    ]

    report = PatternClusterer(
        clustering_config()
    ).analyze(games)

    assert report.status == "insufficient_data"
    assert report.evaluated_opportunities == 0


def test_one_unique_context() -> None:
    """
    A dataset with one unique feature vector should
    not cause K-means to fail.

    All decisions have identical player-relative
    features and the same low-risk classification.
    """

    games = build_repeated_games(
        total_games=8,
        high_failures=0,
        low_failures=0,
    )

    reference_features = games[0].positions[0]

    adjusted = []

    for item in games:
        positions = list(item.positions)

        for index in (0, 2):
            positions[index] = replace(
                reference_features,
                fen=positions[index].fen,
            )

        adjusted.append(
            replace(
                item,
                positions=tuple(positions),
            )
        )

    report = PatternClusterer(
        clustering_config()
    ).analyze(adjusted)

    assert report.status == "no_elevated_risk"
    assert report.clusters_evaluated == 1
    assert report.patterns == ()
