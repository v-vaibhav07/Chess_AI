
"""
ChessDNA AI — PGN Parser Unit Tests
===================================

Tests:
- Standard chess games
- Move notation and FEN positions
- UTF-8 BOM handling
- Multiple games
- Stable game fingerprints
- Comments and variations
- Invalid chess moves
- Custom starting FEN
- Unsupported variants
- Import resource limits
- Invalid input and metadata

No Supabase connection or authentication required.
"""

from __future__ import annotations

from datetime import date

import chess
import pytest

from app.services.pgn_parser import (
    PGNImportLimits,
    PGNLimitError,
    PGNValidationError,
    parse_pgn,
)


# ============================================================
# Fixtures
# ============================================================

SAMPLE_GAME = """
[Event "Friendly"]
[Site "Local"]
[Date "2026.11.23"]
[Round "1"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]
[ECO "C20"]
[TimeControl "600+0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0
"""


SECOND_GAME = """
[Event "Training"]
[Date "2026.11.22"]
[White "Carol"]
[Black "Daniel"]
[Result "1/2-1/2"]

1. d4 d5 2. c4 e6 1/2-1/2
"""


# ============================================================
# Basic Parsing
# ============================================================

def test_parse_single_game() -> None:
    games = parse_pgn(SAMPLE_GAME)

    assert len(games) == 1

    game = games[0]

    assert game.game_number == 1

    assert game.white_player == "Alice"
    assert game.black_player == "Bob"

    assert game.result == "1-0"
    assert game.played_on == date(2026, 11, 23)

    assert game.opening_eco == "C20"
    assert game.time_control == "600+0"

    assert game.ply_count == 6

    assert len(game.pgn_sha256) == 64


def test_san_and_uci_moves() -> None:
    game = parse_pgn(SAMPLE_GAME)[0]

    assert game.moves_san == (
        "e4",
        "e5",
        "Nf3",
        "Nc6",
        "Bb5",
        "a6",
    )

    assert game.moves_uci == (
        "e2e4",
        "e7e5",
        "g1f3",
        "b8c6",
        "f1b5",
        "a7a6",
    )


def test_fen_history_matches_moves() -> None:
    game = parse_pgn(SAMPLE_GAME)[0]

    assert game.starting_fen == (
        chess.STARTING_FEN
    )

    assert len(game.positions_fen) == (
        game.ply_count + 1
    )

    board = chess.Board()

    for index, move_uci in enumerate(
        game.moves_uci,
        start=1,
    ):
        board.push_uci(move_uci)

        assert game.positions_fen[index] == (
            board.fen()
        )

    assert game.final_fen == board.fen()


def test_parse_multiple_games() -> None:
    games = parse_pgn(
        SAMPLE_GAME + "\n\n" + SECOND_GAME
    )

    assert len(games) == 2

    assert games[0].white_player == "Alice"
    assert games[1].white_player == "Carol"

    assert games[0].game_number == 1
    assert games[1].game_number == 2

    assert games[1].ply_count == 4


def test_pgn_without_headers() -> None:
    games = parse_pgn(
        "1. e4 e5 2. Nf3 Nc6 *"
    )

    assert len(games) == 1

    assert games[0].ply_count == 4
    assert games[0].white_player is None
    assert games[0].black_player is None


# ============================================================
# Encoding
# ============================================================

def test_utf8_bom_is_supported() -> None:
    content = SAMPLE_GAME.encode("utf-8-sig")

    game = parse_pgn(content)[0]

    assert game.white_player == "Alice"


def test_invalid_utf8_is_rejected() -> None:
    with pytest.raises(PGNValidationError):
        parse_pgn(b"\xff\xfe")


def test_binary_data_is_rejected() -> None:
    with pytest.raises(PGNValidationError):
        parse_pgn(b"1. e4\x00 e5 *")


def test_empty_file_is_rejected() -> None:
    with pytest.raises(PGNValidationError):
        parse_pgn("   \n\t  ")


# ============================================================
# Normalization and Duplicate Detection
# ============================================================

def test_comments_are_removed() -> None:
    content = """
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 {A central pawn move} e5
2. Nf3 Nc6 *
"""

    game = parse_pgn(content)[0]

    assert game.ply_count == 4
    assert "A central pawn move" not in game.pgn_text


def test_fingerprint_ignores_comments() -> None:
    original = """
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""

    commented = """
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 {Good move} e5
2. Nf3 {Developing the knight} Nc6 *
"""

    first = parse_pgn(original)[0]
    second = parse_pgn(commented)[0]

    assert first.moves_uci == second.moves_uci

    assert first.pgn_sha256 == (
        second.pgn_sha256
    )


def test_different_moves_get_different_hashes() -> None:
    first = parse_pgn(
        "1. e4 e5 *"
    )[0]

    second = parse_pgn(
        "1. d4 d5 *"
    )[0]

    assert first.pgn_sha256 != (
        second.pgn_sha256
    )


# ============================================================
# Chess Move Validation
# ============================================================

def test_illegal_move_is_rejected() -> None:
    invalid = """
[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 2. Nf3 Kxh8 *
"""

    with pytest.raises(PGNValidationError):
        parse_pgn(invalid)


def test_custom_starting_fen() -> None:
    content = """
[Event "Endgame Training"]
[SetUp "1"]
[FEN "7k/8/8/8/8/8/7P/7K w - - 0 1"]
[Result "*"]

1. h3 *
"""

    game = parse_pgn(content)[0]

    assert game.ply_count == 1

    assert game.starting_fen.startswith(
        "7k/8/8/"
    )

    assert game.moves_uci == ("h2h3",)


def test_unsupported_variant_is_rejected() -> None:
    content = """
[Variant "Crazyhouse"]
[Result "*"]

1. e4 e5 *
"""

    with pytest.raises(PGNValidationError):
        parse_pgn(content)


def test_game_without_moves_is_rejected() -> None:
    content = """
[White "Alice"]
[Black "Bob"]
[Result "*"]
"""

    with pytest.raises(PGNValidationError):
        parse_pgn(content)


# ============================================================
# Resource Limits
# ============================================================

def test_file_size_limit() -> None:
    limits = PGNImportLimits(
        max_bytes=20,
    )

    with pytest.raises(PGNLimitError):
        parse_pgn(
            SAMPLE_GAME,
            limits=limits,
        )


def test_maximum_game_count() -> None:
    limits = PGNImportLimits(
        max_games=1,
    )

    content = (
        SAMPLE_GAME
        + "\n\n"
        + SECOND_GAME
    )

    with pytest.raises(PGNLimitError):
        parse_pgn(
            content,
            limits=limits,
        )


def test_maximum_half_moves() -> None:
    limits = PGNImportLimits(
        max_plies_per_game=2,
    )

    with pytest.raises(PGNLimitError):
        parse_pgn(
            SAMPLE_GAME,
            limits=limits,
        )


def test_invalid_limit_configuration() -> None:
    with pytest.raises(ValueError):
        PGNImportLimits(
            max_games=0,
        )

    with pytest.raises(ValueError):
        PGNImportLimits(
            max_bytes=100_000_000,
        )


# ============================================================
# Metadata
# ============================================================

def test_unknown_date_returns_none() -> None:
    content = """
[Date "2026.??.??"]
[Result "*"]

1. e4 e5 *
"""

    game = parse_pgn(content)[0]

    assert game.played_on is None


def test_invalid_input_type_is_rejected() -> None:
    with pytest.raises(PGNValidationError):
        parse_pgn(123)


# ============================================================
# End of PGN Parser Tests
# ============================================================
