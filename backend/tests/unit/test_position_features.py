
"""
ChessDNA AI — Position Feature Tests
====================================

Tests deterministic position features without
Stockfish, PostgreSQL, or external API calls.

Coverage:
- Starting position
- Material values and balance
- Game-phase heuristics
- Pawn structure and passed pawns
- King exposure and checks
- Central control
- Pins and undefended attacked pieces
- Legal moves, captures, checking moves
- Numeric feature vector
- Full-game feature extraction
- Game-history integrity
- Input validation and immutability
"""

from __future__ import annotations

from dataclasses import replace

import chess
import pytest

from app.services.chess_engine import (
    InvalidChessPosition,
)
from app.services.pgn_parser import parse_pgn
from app.services.position_features import (
    PositionFeatureError,
    classify_game_phase,
    extract_game_position_features,
    extract_position_features,
    pawn_structure,
)


SAMPLE_PGN = """
[Event "Feature Test"]
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""


def sample_game():
    return parse_pgn(SAMPLE_PGN)[0]


# ============================================================
# Initial Position
# ============================================================

def test_starting_position() -> None:
    features = extract_position_features(
        chess.Board()
    )

    assert features.game_phase == "opening"
    assert features.side_to_move == "white"

    assert features.material_balance_cp == 0

    assert features.white.material_cp == 4000
    assert features.black.material_cp == 4000

    assert features.white.non_pawn_material_cp == 3200
    assert features.black.non_pawn_material_cp == 3200

    assert features.white.pawn_count == 8
    assert features.black.pawn_count == 8

    assert features.legal_move_count == 20
    assert features.capture_move_count == 0
    assert features.checking_move_count == 0

    assert features.in_check is False


def test_starting_pawn_structure() -> None:
    features = extract_position_features(
        chess.STARTING_FEN
    )

    for side in (features.white, features.black):
        assert side.doubled_pawns == 0
        assert side.isolated_pawns == 0
        assert side.passed_pawns == 0


def test_starting_king_exposure() -> None:
    features = extract_position_features(
        chess.Board()
    )

    assert features.white.king_zone_attacked_squares == 0
    assert features.black.king_zone_attacked_squares == 0


def test_starting_center_control() -> None:
    features = extract_position_features(
        chess.Board()
    )

    assert features.white.center_control_squares == 0
    assert features.black.center_control_squares == 0


# ============================================================
# Material
# ============================================================

def test_material_balance_one_extra_pawn() -> None:
    board = chess.Board(
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
    )

    features = extract_position_features(board)

    assert features.white.material_cp == 100
    assert features.black.material_cp == 0
    assert features.material_balance_cp == 100


def test_material_balance_is_white_minus_black() -> None:
    board = chess.Board(
        "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1"
    )

    features = extract_position_features(board)

    assert features.material_balance_cp == -100
    assert features.side_to_move == "black"


# ============================================================
# Game Phase
# ============================================================

def test_opening_phase() -> None:
    assert classify_game_phase(
        chess.Board()
    ) == "opening"


def test_late_full_material_is_middlegame() -> None:
    board = chess.Board()
    board.fullmove_number = 20

    assert classify_game_phase(board) == "middlegame"


def test_kings_only_is_endgame() -> None:
    board = chess.Board(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 35"
    )

    assert classify_game_phase(board) == "endgame"


# ============================================================
# Pawn Structure
# ============================================================

def test_doubled_and_isolated_pawns() -> None:
    board = chess.Board(
        "k7/8/8/2P5/2P5/P7/P7/4K3 w - - 0 1"
    )

    doubled, isolated, passed = pawn_structure(
        board,
        chess.WHITE,
    )

    assert doubled == 2
    assert isolated == 4
    assert passed == 4


def test_opposing_pawn_blocks_passed_status() -> None:
    board = chess.Board(
        "k7/8/3p4/8/4P3/8/8/7K w - - 0 1"
    )

    features = extract_position_features(board)

    assert features.white.passed_pawns == 0
    assert features.black.passed_pawns == 0


def test_single_unopposed_pawn_is_passed() -> None:
    board = chess.Board(
        "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1"
    )

    features = extract_position_features(board)

    assert features.white.passed_pawns == 1


# ============================================================
# Attack Maps
# ============================================================

def test_center_control_after_e4() -> None:
    board = chess.Board()
    board.push_san("e4")

    features = extract_position_features(board)

    # White's pawn on e4 attacks d5.
    assert features.white.center_control_squares == 1

    assert features.side_to_move == "black"


def test_checked_king_has_exposure() -> None:
    board = chess.Board(
        "k3r3/8/8/8/8/8/8/4K3 w - - 0 1"
    )

    features = extract_position_features(board)

    assert features.in_check is True

    assert (
        features.white.king_zone_attacked_squares
        >= 1
    )


def test_absolute_pin_detected() -> None:
    board = chess.Board(
        "k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1"
    )

    features = extract_position_features(board)

    assert features.white.pinned_pieces == 1
    assert features.black.pinned_pieces == 0


def test_attacked_undefended_piece_detected() -> None:
    board = chess.Board(
        "k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1"
    )

    features = extract_position_features(board)

    # White's rook attacks the black rook on e8;
    # no black piece defends that rook.
    assert (
        features.black.attacked_undefended_pieces
        >= 1
    )


# ============================================================
# Tactical Move Availability
# ============================================================

def test_available_capture_move() -> None:
    board = chess.Board(
        "k7/8/8/8/4p3/3P4/8/4K3 w - - 0 1"
    )

    features = extract_position_features(board)

    assert features.capture_move_count >= 1


def test_checking_moves_are_detected() -> None:
    board = chess.Board(
        "8/k7/8/8/8/8/8/4K2Q w - - 0 1"
    )

    features = extract_position_features(board)

    assert features.checking_move_count > 0


# ============================================================
# Feature Vector
# ============================================================

def test_numeric_feature_vector() -> None:
    features = extract_position_features(
        chess.Board()
    )

    vector = features.to_numeric_features()

    assert vector["white_to_move"] == 1
    assert vector["phase_opening"] == 1
    assert vector["phase_middlegame"] == 0
    assert vector["phase_endgame"] == 0

    assert vector["material_balance_cp"] == 0
    assert vector["white_pawn_count"] == 8
    assert vector["black_pawn_count"] == 8

    assert all(
        isinstance(value, int)
        for value in vector.values()
    )


def test_numeric_vector_has_stable_keys() -> None:
    opening = extract_position_features(
        chess.Board()
    )

    endgame = extract_position_features(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 35"
    )

    assert (
        opening.to_numeric_features().keys()
        == endgame.to_numeric_features().keys()
    )


def test_numeric_vector_does_not_contain_fen() -> None:
    features = extract_position_features(
        chess.Board()
    )

    vector = features.to_numeric_features()

    assert "fen" not in vector


# ============================================================
# Full Game
# ============================================================

def test_extract_full_game_positions() -> None:
    game = sample_game()

    snapshots = extract_game_position_features(
        game
    )

    assert len(snapshots) == 5

    assert snapshots[0].fen == game.starting_fen
    assert snapshots[-1].fen == game.final_fen


def test_full_game_side_to_move_alternates() -> None:
    snapshots = extract_game_position_features(
        sample_game()
    )

    assert [
        item.side_to_move
        for item in snapshots
    ] == [
        "white",
        "black",
        "white",
        "black",
        "white",
    ]


def test_full_game_position_counts() -> None:
    game = sample_game()

    snapshots = extract_game_position_features(
        game
    )

    assert len(snapshots) == game.ply_count + 1


def test_corrupted_game_history_is_rejected() -> None:
    game = sample_game()

    corrupted = replace(
        game,
        positions_fen=(
            game.positions_fen[0],
            "invalid-fen",
            *game.positions_fen[2:],
        ),
    )

    with pytest.raises(PositionFeatureError):
        extract_game_position_features(corrupted)


def test_invalid_stored_move_is_rejected() -> None:
    game = sample_game()

    corrupted = replace(
        game,
        moves_uci=(
            "e2e5",
            *game.moves_uci[1:],
        ),
    )

    with pytest.raises(PositionFeatureError):
        extract_game_position_features(corrupted)


def test_wrong_position_count_is_rejected() -> None:
    game = sample_game()

    corrupted = replace(
        game,
        positions_fen=game.positions_fen[:-1],
    )

    with pytest.raises(PositionFeatureError):
        extract_game_position_features(corrupted)


# ============================================================
# Input Validation
# ============================================================

def test_invalid_fen_is_rejected() -> None:
    with pytest.raises(InvalidChessPosition):
        extract_position_features(
            "not-a-valid-fen"
        )


def test_missing_king_is_rejected() -> None:
    with pytest.raises(InvalidChessPosition):
        extract_position_features(
            "8/8/8/8/8/8/8/4K3 w - - 0 1"
        )


def test_invalid_input_type_is_rejected() -> None:
    with pytest.raises(InvalidChessPosition):
        extract_position_features(123)


def test_original_board_is_unchanged() -> None:
    board = chess.Board()
    original_fen = board.fen()

    extract_position_features(board)

    assert board.fen() == original_fen


def test_extraction_is_deterministic() -> None:
    board = chess.Board()

    first = extract_position_features(board)
    second = extract_position_features(board)

    assert first == second
