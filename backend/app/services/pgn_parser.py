
"""
ChessDNA AI — PGN Parser
========================

Safely parse uploaded chess games in Portable Game
Notation (PGN).

Features:
- UTF-8 / UTF-8 BOM decoding
- Single and multi-game PGN files
- Legal move validation
- Standard chess and custom starting FEN positions
- SAN and UCI move sequences
- FEN after every half-move
- Player and game metadata extraction
- Normalized PGN for storage
- Stable SHA-256 fingerprints for deduplication
- File-size, game-count, and move-count limits

The parser intentionally excludes comments and side
variations from stored normalized PGN. Those are not
needed for the initial game-analysis pipeline.

No database connections or external network calls.
"""

from __future__ import annotations

import hashlib
import io
import json
import re

from dataclasses import dataclass
from datetime import date, datetime

import chess
import chess.pgn


# ============================================================
# Import Limits
# ============================================================

@dataclass(frozen=True, slots=True)
class PGNImportLimits:
    """Resource limits for one PGN import request."""

    max_bytes: int = 2_000_000
    max_games: int = 100
    max_plies_per_game: int = 500

    def __post_init__(self) -> None:
        upper_bounds = {
            "max_bytes": 5_000_000,
            "max_games": 200,
            "max_plies_per_game": 1_000,
        }

        for field_name, upper_bound in upper_bounds.items():
            value = getattr(self, field_name)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= upper_bound
            ):
                raise ValueError(
                    f"{field_name} must be an integer "
                    f"between 1 and {upper_bound}."
                )


DEFAULT_LIMITS = PGNImportLimits()


# ============================================================
# Parser Errors
# ============================================================

class PGNImportError(ValueError):
    """Base class for invalid PGN imports."""


class PGNValidationError(PGNImportError):
    """PGN content or game moves are invalid."""


class PGNLimitError(PGNImportError):
    """The import exceeds configured resource limits."""


# ============================================================
# Parsed Game Structure
# ============================================================

@dataclass(frozen=True, slots=True)
class ParsedGame:
    """
    Validated game data ready for application services.

    positions_fen[0] is the starting position.

    positions_fen[n] is the position after n half-moves.

    The UUID of the authenticated owner is intentionally
    absent. The future API supplies ownership separately.
    """

    game_number: int

    pgn_text: str
    pgn_sha256: str

    headers: dict[str, str]

    white_player: str | None
    black_player: str | None

    result: str
    played_on: date | None

    opening_eco: str | None
    time_control: str | None

    starting_fen: str
    final_fen: str

    moves_san: tuple[str, ...]
    moves_uci: tuple[str, ...]
    positions_fen: tuple[str, ...]

    ply_count: int


# ============================================================
# Metadata Helpers
# ============================================================

VALID_RESULTS = {
    "1-0",
    "0-1",
    "1/2-1/2",
    "*",
}


def optional_header(
    headers: dict[str, str],
    name: str,
    *,
    max_length: int,
    game_number: int,
) -> str | None:
    """Normalize optional metadata safely."""

    value = headers.get(name, "").strip()

    if value in ("", "?"):
        return None

    if len(value) > max_length:
        raise PGNValidationError(
            f"Game {game_number}: {name} header "
            "exceeds the allowed length."
        )

    return value


def parse_game_date(
    raw_date: str | None,
) -> date | None:
    """
    Parse an exact YYYY.MM.DD date.

    Unknown or incomplete PGN dates become None.
    """

    if not raw_date:
        return None

    if not re.fullmatch(
        r"\d{4}\.\d{2}\.\d{2}",
        raw_date,
    ):
        return None

    try:
        return datetime.strptime(
            raw_date,
            "%Y.%m.%d",
        ).date()

    except ValueError:
        return None


def normalize_eco(
    raw_eco: str | None,
) -> str | None:
    """Keep only standard ECO codes such as B12."""

    if not raw_eco:
        return None

    value = raw_eco.strip().upper()

    if re.fullmatch(r"[A-E][0-9]{2}", value):
        return value

    return None


# ============================================================
# Game Validation and Conversion
# ============================================================

def build_parsed_game(
    game: chess.pgn.Game,
    game_number: int,
    limits: PGNImportLimits,
) -> ParsedGame:
    """
    Validate one game and generate analysis-ready data.
    """

    if game.errors:
        raise PGNValidationError(
            f"Game {game_number}: invalid or illegal "
            "chess moves were found."
        )

    headers = dict(game.headers)

    variant = headers.get(
        "Variant",
        "Standard",
    ).strip().lower()

    if variant not in ("", "standard", "chess"):
        raise PGNValidationError(
            f"Game {game_number}: only standard chess "
            "is currently supported."
        )

    result = headers.get("Result", "*").strip()

    if result not in VALID_RESULTS:
        raise PGNValidationError(
            f"Game {game_number}: invalid game result."
        )

    white_player = optional_header(
        headers,
        "White",
        max_length=100,
        game_number=game_number,
    )

    black_player = optional_header(
        headers,
        "Black",
        max_length=100,
        game_number=game_number,
    )

    time_control = optional_header(
        headers,
        "TimeControl",
        max_length=32,
        game_number=game_number,
    )

    opening_eco = normalize_eco(
        headers.get("ECO")
    )

    played_on = parse_game_date(
        headers.get("Date")
    )

    try:
        board = game.board()

    except (ValueError, TypeError) as exc:
        raise PGNValidationError(
            f"Game {game_number}: invalid starting "
            "chess position."
        ) from exc

    moves_san: list[str] = []
    moves_uci: list[str] = []

    positions_fen: list[str] = [
        board.fen()
    ]

    starting_fen = board.fen()

    for move in game.mainline_moves():

        if len(moves_uci) >= limits.max_plies_per_game:
            raise PGNLimitError(
                f"Game {game_number}: exceeds the "
                "maximum allowed number of half-moves."
            )

        if not board.is_legal(move):
            raise PGNValidationError(
                f"Game {game_number}: an illegal "
                "move was encountered."
            )

        moves_san.append(
            board.san(move)
        )

        moves_uci.append(
            move.uci()
        )

        board.push(move)

        positions_fen.append(
            board.fen()
        )

    if not moves_uci:
        raise PGNValidationError(
            f"Game {game_number}: no chess moves "
            "were found."
        )

    # Store the mainline without user-provided comments
    # or alternative variations.
    exporter = chess.pgn.StringExporter(
        headers=True,
        variations=False,
        comments=False,
    )

    normalized_pgn = (
        game.accept(exporter).strip() + "\n"
    )

    # Fingerprint only the features defining the game.
    # Differences in comments or PGN whitespace do
    # not produce a new database game.
    fingerprint_data = {
        "initial_fen": starting_fen,
        "white": (
            white_player.casefold()
            if white_player
            else None
        ),
        "black": (
            black_player.casefold()
            if black_player
            else None
        ),
        "date": (
            played_on.isoformat()
            if played_on
            else None
        ),
        "event": headers.get("Event", "").strip(),
        "round": headers.get("Round", "").strip(),
        "result": result,
        "moves": moves_uci,
    }

    fingerprint_json = json.dumps(
        fingerprint_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    fingerprint = hashlib.sha256(
        fingerprint_json.encode("utf-8")
    ).hexdigest()

    return ParsedGame(
        game_number=game_number,
        pgn_text=normalized_pgn,
        pgn_sha256=fingerprint,
        headers=headers,
        white_player=white_player,
        black_player=black_player,
        result=result,
        played_on=played_on,
        opening_eco=opening_eco,
        time_control=time_control,
        starting_fen=starting_fen,
        final_fen=board.fen(),
        moves_san=tuple(moves_san),
        moves_uci=tuple(moves_uci),
        positions_fen=tuple(positions_fen),
        ply_count=len(moves_uci),
    )


# ============================================================
# Public Parsing API
# ============================================================

def parse_pgn(
    content: bytes | str,
    *,
    limits: PGNImportLimits | None = None,
) -> list[ParsedGame]:
    """
    Parse a complete PGN import into validated games.

    Args:
        content:
            Uploaded PGN bytes or text.

        limits:
            Optional resource limits. If omitted,
            safe application defaults are used.

    Returns:
        List of validated ParsedGame objects.

    Raises:
        PGNValidationError:
            Invalid encoding, moves, or game data.

        PGNLimitError:
            Too many bytes, games, or half-moves.

    Important:
        This is an all-or-nothing parser.

        If any game is invalid, no parsed game list
        is returned. Database persistence will happen
        in a separate authenticated service.
    """

    effective_limits = limits or DEFAULT_LIMITS

    if not isinstance(
        effective_limits,
        PGNImportLimits,
    ):
        raise TypeError(
            "limits must be a PGNImportLimits instance."
        )

    if isinstance(content, str):
        try:
            raw_bytes = content.encode("utf-8")

        except UnicodeError as exc:
            raise PGNValidationError(
                "PGN contains invalid text encoding."
            ) from exc

    elif isinstance(content, bytes):
        raw_bytes = content

    else:
        raise PGNValidationError(
            "PGN content must be bytes or text."
        )

    if len(raw_bytes) > effective_limits.max_bytes:
        raise PGNLimitError(
            "PGN file exceeds the maximum allowed size."
        )

    try:
        text = raw_bytes.decode("utf-8-sig")

    except UnicodeDecodeError as exc:
        raise PGNValidationError(
            "PGN must use valid UTF-8 encoding."
        ) from exc

    if "\x00" in text:
        raise PGNValidationError(
            "PGN contains invalid binary data."
        )

    if not text.strip():
        raise PGNValidationError(
            "PGN file is empty."
        )

    stream = io.StringIO(text)

    parsed_games: list[ParsedGame] = []

    while True:
        try:
            game = chess.pgn.read_game(stream)

        except Exception as exc:
            raise PGNValidationError(
                "Unable to parse the PGN file."
            ) from exc

        if game is None:
            break

        if len(parsed_games) >= effective_limits.max_games:
            raise PGNLimitError(
                "PGN contains too many games."
            )

        game_number = len(parsed_games) + 1

        parsed = build_parsed_game(
            game=game,
            game_number=game_number,
            limits=effective_limits,
        )

        parsed_games.append(parsed)

    if not parsed_games:
        raise PGNValidationError(
            "No valid chess games were found."
        )

    return parsed_games
