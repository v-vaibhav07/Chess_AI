
"""
ChessDNA AI — Position Feature Extraction
=========================================

Extract deterministic features from standard chess
positions for future player weakness-pattern analysis.

Features include:
- Game phase (heuristic)
- Material balance
- Pawn structure
- Passed, isolated and doubled pawns
- King-zone exposure
- Central square control
- Absolutely pinned pieces
- Attacked, undefended pieces
- Legal moves, captures and checking moves

No Stockfish process, database or network is needed.

Important:
Attack maps describe geometric attacks, including
attacks by pinned pieces. They are not equivalent to
safe captures, tactical soundness or engine evaluations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import chess

from app.services.chess_engine import validated_board
from app.services.pgn_parser import ParsedGame


GamePhase = Literal[
    "opening",
    "middlegame",
    "endgame",
]

SideName = Literal["white", "black"]

CENTER_SQUARES = (
    chess.D4,
    chess.E4,
    chess.D5,
    chess.E5,
)

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
}


class PositionFeatureError(ValueError):
    """An imported game's position history is invalid."""


@dataclass(frozen=True, slots=True)
class SidePositionFeatures:
    """Chess features for one color."""

    material_cp: int
    non_pawn_material_cp: int
    pawn_count: int

    doubled_pawns: int
    isolated_pawns: int
    passed_pawns: int

    pinned_pieces: int
    attacked_undefended_pieces: int

    center_control_squares: int
    king_zone_attacked_squares: int


@dataclass(frozen=True, slots=True)
class PositionFeatures:
    """Complete deterministic feature snapshot."""

    fen: str
    side_to_move: SideName
    game_phase: GamePhase

    fullmove_number: int
    halfmove_clock: int

    material_balance_cp: int

    in_check: bool

    legal_move_count: int
    capture_move_count: int
    checking_move_count: int

    white: SidePositionFeatures
    black: SidePositionFeatures

    def to_numeric_features(self) -> dict[str, int]:
        """
        Flatten measurements into numeric ML features.

        This excludes identifiers and FEN text.
        Feature names and meanings should be versioned
        before training a persistent production model.
        """

        values: dict[str, int] = {
            "white_to_move": int(
                self.side_to_move == "white"
            ),
            "phase_opening": int(
                self.game_phase == "opening"
            ),
            "phase_middlegame": int(
                self.game_phase == "middlegame"
            ),
            "phase_endgame": int(
                self.game_phase == "endgame"
            ),
            "fullmove_number": self.fullmove_number,
            "halfmove_clock": self.halfmove_clock,
            "material_balance_cp": self.material_balance_cp,
            "in_check": int(self.in_check),
            "legal_move_count": self.legal_move_count,
            "capture_move_count": self.capture_move_count,
            "checking_move_count": self.checking_move_count,
        }

        for prefix, side in (
            ("white", self.white),
            ("black", self.black),
        ):
            values[f"{prefix}_material_cp"] = (
                side.material_cp
            )
            values[f"{prefix}_non_pawn_material_cp"] = (
                side.non_pawn_material_cp
            )
            values[f"{prefix}_pawn_count"] = (
                side.pawn_count
            )
            values[f"{prefix}_doubled_pawns"] = (
                side.doubled_pawns
            )
            values[f"{prefix}_isolated_pawns"] = (
                side.isolated_pawns
            )
            values[f"{prefix}_passed_pawns"] = (
                side.passed_pawns
            )
            values[f"{prefix}_pinned_pieces"] = (
                side.pinned_pieces
            )
            values[
                f"{prefix}_attacked_undefended_pieces"
            ] = side.attacked_undefended_pieces
            values[f"{prefix}_center_control_squares"] = (
                side.center_control_squares
            )
            values[
                f"{prefix}_king_zone_attacked_squares"
            ] = side.king_zone_attacked_squares

        return values


# ============================================================
# Material and Game Phase
# ============================================================

def material_for_color(
    board: chess.Board,
    color: chess.Color,
    *,
    include_pawns: bool = True,
) -> int:
    """Calculate conventional material value in centipawns."""

    return sum(
        value * len(board.pieces(piece_type, color))
        for piece_type, value in PIECE_VALUES.items()
        if include_pawns or piece_type != chess.PAWN
    )


def classify_game_phase(
    board: chess.Board,
) -> GamePhase:
    """
    Classify the position using a documented heuristic.

    Opening:
        Early full-move number and substantial
        remaining non-pawn material.

    Endgame:
        Low combined non-pawn material.

    All remaining positions are middlegames.

    These labels are approximations, not definitive
    chess-theoretical phase boundaries.
    """

    total_non_pawn = (
        material_for_color(
            board, chess.WHITE, include_pawns=False
        )
        + material_for_color(
            board, chess.BLACK, include_pawns=False
        )
    )

    if total_non_pawn <= 2600:
        return "endgame"

    if (
        board.fullmove_number <= 12
        and total_non_pawn >= 4800
    ):
        return "opening"

    return "middlegame"


# ============================================================
# Pawn Structure
# ============================================================

def pawn_structure(
    board: chess.Board,
    color: chess.Color,
) -> tuple[int, int, int]:
    """
    Return doubled, isolated and passed pawn counts.

    Doubled:
        Extra friendly pawns on the same file.

    Isolated:
        Pawns with no friendly pawn anywhere on
        either adjacent file.

    Passed:
        Pawns with no opposing pawn on their file
        or adjacent files ahead of them.

    Multiple passed pawns on one file are counted
    individually. Blocked passed pawns still count.
    """

    own_pawns = tuple(
        board.pieces(chess.PAWN, color)
    )

    enemy_pawns = tuple(
        board.pieces(chess.PAWN, not color)
    )

    file_counts = [0] * 8

    for square in own_pawns:
        file_counts[chess.square_file(square)] += 1

    doubled = sum(
        max(0, count - 1)
        for count in file_counts
    )

    isolated = 0
    passed = 0

    for square in own_pawns:
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)

        neighbors = (
            file_counts[file_index - 1]
            if file_index > 0
            else 0
        ) + (
            file_counts[file_index + 1]
            if file_index < 7
            else 0
        )

        if neighbors == 0:
            isolated += 1

        is_passed = True

        for enemy_square in enemy_pawns:
            enemy_file = chess.square_file(
                enemy_square
            )

            if abs(enemy_file - file_index) > 1:
                continue

            enemy_rank = chess.square_rank(
                enemy_square
            )

            enemy_ahead = (
                enemy_rank > rank_index
                if color == chess.WHITE
                else enemy_rank < rank_index
            )

            if enemy_ahead:
                is_passed = False
                break

        if is_passed:
            passed += 1

    return doubled, isolated, passed


# ============================================================
# King Zone
# ============================================================

def king_zone_attacks(
    board: chess.Board,
    color: chess.Color,
) -> int:
    """
    Count squares in a king's immediate zone
    attacked by the opponent.

    The zone contains the king's square plus up
    to eight adjacent squares.

    This is an exposure indicator, not a complete
    king-safety evaluation.
    """

    king_square = board.king(color)

    if king_square is None:
        raise PositionFeatureError(
            "Position has no king."
        )

    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)

    attacked = 0

    for file_delta in (-1, 0, 1):
        for rank_delta in (-1, 0, 1):
            file_index = king_file + file_delta
            rank_index = king_rank + rank_delta

            if not (
                0 <= file_index <= 7
                and 0 <= rank_index <= 7
            ):
                continue

            square = chess.square(
                file_index,
                rank_index,
            )

            if board.is_attacked_by(
                not color,
                square,
            ):
                attacked += 1

    return attacked


# ============================================================
# Side Features
# ============================================================

def extract_side_features(
    board: chess.Board,
    color: chess.Color,
) -> SidePositionFeatures:
    """Extract metrics for one side of the board."""

    doubled, isolated, passed = pawn_structure(
        board,
        color,
    )

    pinned = 0
    attacked_undefended = 0

    for square, piece in board.piece_map().items():
        if piece.color != color:
            continue

        if piece.piece_type == chess.KING:
            continue

        if board.is_pinned(color, square):
            pinned += 1

        if (
            board.is_attacked_by(not color, square)
            and not board.is_attacked_by(color, square)
        ):
            attacked_undefended += 1

    center_control = sum(
        board.is_attacked_by(color, square)
        for square in CENTER_SQUARES
    )

    return SidePositionFeatures(
        material_cp=material_for_color(
            board, color
        ),
        non_pawn_material_cp=material_for_color(
            board,
            color,
            include_pawns=False,
        ),
        pawn_count=len(
            board.pieces(chess.PAWN, color)
        ),
        doubled_pawns=doubled,
        isolated_pawns=isolated,
        passed_pawns=passed,
        pinned_pieces=pinned,
        attacked_undefended_pieces=attacked_undefended,
        center_control_squares=center_control,
        king_zone_attacked_squares=king_zone_attacks(
            board, color
        ),
    )


# ============================================================
# Single Position Extraction
# ============================================================

def extract_position_features(
    position: chess.Board | str,
) -> PositionFeatures:
    """
    Analyze a valid standard chess position.

    Accepts a Board or FEN string.

    Does not mutate the caller's board and never
    invokes a chess engine.
    """

    board = validated_board(position)

    legal_moves = list(board.legal_moves)

    captures = sum(
        board.is_capture(move)
        for move in legal_moves
    )

    checking_moves = sum(
        board.gives_check(move)
        for move in legal_moves
    )

    white = extract_side_features(
        board,
        chess.WHITE,
    )

    black = extract_side_features(
        board,
        chess.BLACK,
    )

    return PositionFeatures(
        fen=board.fen(),
        side_to_move=(
            "white" if board.turn else "black"
        ),
        game_phase=classify_game_phase(board),
        fullmove_number=board.fullmove_number,
        halfmove_clock=board.halfmove_clock,
        material_balance_cp=(
            white.material_cp - black.material_cp
        ),
        in_check=board.is_check(),
        legal_move_count=len(legal_moves),
        capture_move_count=captures,
        checking_move_count=checking_moves,
        white=white,
        black=black,
    )


# ============================================================
# Full PGN Position Extraction
# ============================================================

def extract_game_position_features(
    game: ParsedGame,
) -> tuple[PositionFeatures, ...]:
    """
    Extract position snapshots for an imported game.

    Validate the stored move/FEN sequence before
    returning features. The initial position is
    included, so N plies produce N+1 snapshots.

    This function does not evaluate move quality;
    combine it with MistakeDetector reports later.
    """

    if not isinstance(game, ParsedGame):
        raise PositionFeatureError(
            "Expected a ParsedGame."
        )

    if (
        game.ply_count < 1
        or len(game.moves_uci) != game.ply_count
        or len(game.positions_fen) != game.ply_count + 1
    ):
        raise PositionFeatureError(
            "Game move and position counts disagree."
        )

    board = validated_board(game.starting_fen)

    if board.fen() != game.positions_fen[0]:
        raise PositionFeatureError(
            "Initial FEN does not match game history."
        )

    snapshots = [
        extract_position_features(board)
    ]

    for index, move_uci in enumerate(
        game.moves_uci
    ):
        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError as exc:
            raise PositionFeatureError(
                "Invalid stored chess move."
            ) from exc

        if not board.is_legal(move):
            raise PositionFeatureError(
                "Illegal move in game history."
            )

        board.push(move)

        if board.fen() != game.positions_fen[index + 1]:
            raise PositionFeatureError(
                "Position history does not match moves."
            )

        snapshots.append(
            extract_position_features(board)
        )

    if board.fen() != game.final_fen:
        raise PositionFeatureError(
            "Final position does not match game."
        )

    return tuple(snapshots)
