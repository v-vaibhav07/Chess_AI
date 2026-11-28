
"""
ChessDNA AI — Full-Game Mistake Detector
========================================

Connects the PGN parser to the Stockfish service.

Features:
- Analyze an entire validated chess game
- Evaluate each board position once
- Correctly normalize White and Black evaluations
- Calculate centipawn loss
- Classify best moves, good moves, inaccuracies,
  mistakes, and blunders
- Detect missed forced mates and newly allowed mates
- Handle terminal checkmate positions
- Produce separate White and Black statistics
- Validate game history before expensive analysis
- Preserve all original chess positions

Move classifications are configurable heuristics.
They are not Chess.com's proprietary move ratings.

This module does not access the database or network.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import chess

from app.services.chess_engine import (
    PositionEvaluation,
    StockfishService,
)
from app.services.pgn_parser import ParsedGame


# ============================================================
# Types and Errors
# ============================================================

MoveQuality = Literal[
    "best",
    "good",
    "inaccuracy",
    "mistake",
    "blunder",
    "unscored",
]


class MistakeDetectionError(ValueError):
    """Game data or engine results are inconsistent."""


# ============================================================
# Configurable Thresholds
# ============================================================

@dataclass(frozen=True, slots=True)
class MistakeThresholds:
    """
    Centipawn-loss classification thresholds.

    Default heuristic:
        0–49   : good
        50–99  : inaccuracy
        100–199: mistake
        200+   : blunder

    Exact engine-best moves are labeled 'best'.

    Mate scores require separate handling and are
    never converted into arbitrary centipawn values.
    """

    inaccuracy_cp: int = 50
    mistake_cp: int = 100
    blunder_cp: int = 200

    def __post_init__(self) -> None:
        values = (
            self.inaccuracy_cp,
            self.mistake_cp,
            self.blunder_cp,
        )

        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            for value in values
        ):
            raise ValueError(
                "Centipawn thresholds must be integers."
            )

        if not (
            0 < self.inaccuracy_cp
            < self.mistake_cp
            < self.blunder_cp
            <= 10_000
        ):
            raise ValueError(
                "Thresholds must be positive, strictly "
                "increasing, and at most 10000."
            )


# ============================================================
# Move Assessment
# ============================================================

@dataclass(frozen=True, slots=True)
class MoveAssessment:
    """Analysis results for one played half-move."""

    ply: int
    move_number: int

    mover: Literal["white", "black"]

    move_uci: str
    move_san: str

    fen_before: str
    fen_after: str

    best_move_uci: str | None
    played_best_move: bool | None

    classification: MoveQuality
    centipawn_loss: int | None

    evaluation_before: PositionEvaluation
    evaluation_after: PositionEvaluation

    explanation: str


# ============================================================
# Player Statistics
# ============================================================

@dataclass(frozen=True, slots=True)
class PlayerMistakeStats:
    """Aggregated move-quality statistics for one side."""

    color: Literal["white", "black"]

    total_moves: int
    scored_moves: int

    average_centipawn_loss: float | None

    best_moves: int
    good_moves: int
    inaccuracies: int
    mistakes: int
    blunders: int
    unscored_moves: int


# ============================================================
# Complete Game Report
# ============================================================

@dataclass(frozen=True, slots=True)
class GameMistakeReport:
    """Full Stockfish analysis of one imported PGN game."""

    game_sha256: str

    total_plies: int
    positions_evaluated: int

    white: PlayerMistakeStats
    black: PlayerMistakeStats

    moves: tuple[MoveAssessment, ...]


# ============================================================
# Evaluation Perspective
# ============================================================

def evaluation_for_color(
    evaluation: PositionEvaluation,
    color: chess.Color,
) -> PositionEvaluation:
    """
    Convert a White-perspective score into the mover's
    perspective without another engine search.

    Example:
        White evaluation: +120 CP

        White perspective: +120 CP
        Black perspective: -120 CP

    Mate distances also change sign when perspective
    changes. The actual mate winner does not change.
    """

    if evaluation.perspective != "white":
        raise MistakeDetectionError(
            "Expected a White-perspective evaluation."
        )

    if color == chess.WHITE:
        return evaluation

    if color != chess.BLACK:
        raise MistakeDetectionError(
            "Invalid chess color."
        )

    centipawns = (
        -evaluation.centipawns
        if evaluation.centipawns is not None
        else None
    )

    mate_in = (
        -evaluation.mate_in
        if evaluation.mate_in is not None
        else None
    )

    return replace(
        evaluation,
        perspective="black",
        centipawns=centipawns,
        mate_in=mate_in,
    )


# ============================================================
# Pure Move-Quality Classification
# ============================================================

def classify_move_quality(
    *,
    before: PositionEvaluation,
    after: PositionEvaluation,
    move_uci: str,
    mover: chess.Color,
    thresholds: MistakeThresholds,
) -> tuple[
    MoveQuality,
    int | None,
    bool | None,
    str,
]:
    """
    Classify one move using evaluations from the SAME
    player's perspective.

    Returns:
        classification
        centipawn_loss
        played_best_move
        explanation

    Forced-mate situations take precedence over
    ordinary centipawn thresholds.
    """

    mover_name = (
        "white" if mover == chess.WHITE else "black"
    )

    opponent_name = (
        "black" if mover == chess.WHITE else "white"
    )

    if (
        before.perspective != mover_name
        or after.perspective != mover_name
    ):
        raise MistakeDetectionError(
            "Move evaluations must use the "
            "same mover perspective."
        )

    best_move = before.best_move_uci

    played_best = (
        move_uci == best_move
        if best_move is not None
        else None
    )

    if (
        before.centipawns is not None
        and after.centipawns is not None
    ):
        centipawn_loss = max(
            0,
            before.centipawns - after.centipawns,
        )
    else:
        centipawn_loss = None

    # --------------------------------------------------------
    # Checkmate delivered
    # --------------------------------------------------------

    if (
        after.terminal
        and after.mate_in == 0
        and after.mate_winner == mover_name
    ):
        return (
            "best",
            centipawn_loss,
            played_best,
            "Delivered checkmate.",
        )

    # --------------------------------------------------------
    # Lost a forced winning mate
    # --------------------------------------------------------

    if (
        before.mate_in is not None
        and before.mate_in > 0
        and before.mate_winner == mover_name
        and after.mate_winner != mover_name
    ):
        return (
            "blunder",
            centipawn_loss,
            played_best,
            "Lost a previously forced winning mate.",
        )

    # --------------------------------------------------------
    # Newly allowed an opponent's forced mate
    # --------------------------------------------------------

    if (
        after.mate_winner == opponent_name
        and before.mate_winner != opponent_name
    ):
        return (
            "blunder",
            centipawn_loss,
            played_best,
            "Allowed a new forced mate for the opponent.",
        )

    # --------------------------------------------------------
    # Stockfish's first-choice move
    # --------------------------------------------------------

    if played_best is True:
        return (
            "best",
            centipawn_loss,
            played_best,
            "Matched the engine's top move.",
        )

    # --------------------------------------------------------
    # Mate scores cannot be converted to centipawns
    # --------------------------------------------------------

    if centipawn_loss is None:
        return (
            "unscored",
            None,
            played_best,
            "A forced-mate evaluation prevents "
            "ordinary centipawn-loss scoring.",
        )

    # --------------------------------------------------------
    # Centipawn-loss thresholds
    # --------------------------------------------------------

    if centipawn_loss >= thresholds.blunder_cp:
        return (
            "blunder",
            centipawn_loss,
            played_best,
            "Large evaluation loss.",
        )

    if centipawn_loss >= thresholds.mistake_cp:
        return (
            "mistake",
            centipawn_loss,
            played_best,
            "Significant evaluation loss.",
        )

    if centipawn_loss >= thresholds.inaccuracy_cp:
        return (
            "inaccuracy",
            centipawn_loss,
            played_best,
            "Moderate evaluation loss.",
        )

    return (
        "good",
        centipawn_loss,
        played_best,
        "Small or no evaluation loss.",
    )


# ============================================================
# Player Statistics Builder
# ============================================================

def build_player_stats(
    assessments: tuple[MoveAssessment, ...],
    color: Literal["white", "black"],
) -> PlayerMistakeStats:
    """Aggregate move-quality statistics for one side."""

    own_moves = [
        item
        for item in assessments
        if item.mover == color
    ]

    losses = [
        item.centipawn_loss
        for item in own_moves
        if item.centipawn_loss is not None
    ]

    average_loss = (
        round(sum(losses) / len(losses), 2)
        if losses
        else None
    )

    def count(label: MoveQuality) -> int:
        return sum(
            item.classification == label
            for item in own_moves
        )

    return PlayerMistakeStats(
        color=color,
        total_moves=len(own_moves),
        scored_moves=len(losses),
        average_centipawn_loss=average_loss,
        best_moves=count("best"),
        good_moves=count("good"),
        inaccuracies=count("inaccuracy"),
        mistakes=count("mistake"),
        blunders=count("blunder"),
        unscored_moves=count("unscored"),
    )


# ============================================================
# Full-Game Analyzer
# ============================================================

class MistakeDetector:
    """
    Analyze an entire ParsedGame with Stockfish.

    Example:
        detector = MistakeDetector(engine)
        report = detector.analyze_game(parsed_game)

    Performance:
        N played half-moves require N+1 position searches.

        Evaluations are reused for adjacent moves.

    The caller owns the Stockfish process lifecycle.
    """

    def __init__(
        self,
        engine: StockfishService,
        *,
        thresholds: MistakeThresholds | None = None,
        max_plies: int = 500,
    ) -> None:
        if (
            isinstance(max_plies, bool)
            or not isinstance(max_plies, int)
            or not 1 <= max_plies <= 1000
        ):
            raise ValueError(
                "max_plies must be between 1 and 1000."
            )

        self.engine = engine

        self.thresholds = (
            thresholds or MistakeThresholds()
        )

        self.max_plies = max_plies

    # --------------------------------------------------------
    # Reconstruct and validate game history
    # --------------------------------------------------------

    def _build_boards(
        self,
        game: ParsedGame,
    ) -> list[chess.Board]:
        """
        Reconstruct the game before invoking Stockfish.

        Reject inconsistent or corrupted position data.
        """

        if not isinstance(game, ParsedGame):
            raise MistakeDetectionError(
                "Expected a validated ParsedGame."
            )

        if (
            game.ply_count < 1
            or game.ply_count > self.max_plies
        ):
            raise MistakeDetectionError(
                "Game move count is outside the "
                "analysis limits."
            )

        if (
            len(game.moves_uci) != game.ply_count
            or len(game.moves_san) != game.ply_count
            or len(game.positions_fen)
            != game.ply_count + 1
        ):
            raise MistakeDetectionError(
                "PGN move and position counts disagree."
            )

        try:
            board = chess.Board(game.starting_fen)
        except ValueError as exc:
            raise MistakeDetectionError(
                "Invalid starting FEN."
            ) from exc

        if not board.is_valid():
            raise MistakeDetectionError(
                "Starting chess position is not valid."
            )

        if board.fen() != game.positions_fen[0]:
            raise MistakeDetectionError(
                "Starting position history mismatch."
            )

        boards = [
            board.copy(stack=True)
        ]

        for index, move_uci in enumerate(
            game.moves_uci
        ):
            try:
                move = chess.Move.from_uci(move_uci)
            except ValueError as exc:
                raise MistakeDetectionError(
                    "Invalid stored UCI move."
                ) from exc

            if not board.is_legal(move):
                raise MistakeDetectionError(
                    "Stored game contains an illegal move."
                )

            expected_san = board.san(move)

            if expected_san != game.moves_san[index]:
                raise MistakeDetectionError(
                    "Stored SAN and UCI moves disagree."
                )

            board.push(move)

            if board.fen() != game.positions_fen[index + 1]:
                raise MistakeDetectionError(
                    "Stored FEN history is inconsistent."
                )

            boards.append(
                board.copy(stack=True)
            )

        if board.fen() != game.final_fen:
            raise MistakeDetectionError(
                "Final game position mismatch."
            )

        return boards

    # --------------------------------------------------------
    # Analyze one complete game
    # --------------------------------------------------------

    def analyze_game(
        self,
        game: ParsedGame,
    ) -> GameMistakeReport:
        """
        Evaluate every position and classify every move.

        This operation is synchronous and potentially
        CPU-intensive.

        Call it from a worker thread or task worker,
        never directly inside an async event loop.

        Engine failures propagate to the caller.
        No partial report is returned on failure.
        """

        boards = self._build_boards(game)

        evaluations: list[PositionEvaluation] = []

        # Evaluate every unique step in the game once.
        # The same evaluation is reused as the end of
        # one move and the start of the next.
        for board in boards:
            evaluation = self.engine.analyze_position(
                board,
                perspective=chess.WHITE,
            )

            if (
                evaluation.perspective != "white"
                or evaluation.fen != board.fen()
            ):
                raise MistakeDetectionError(
                    "Engine evaluation does not match "
                    "the requested position."
                )

            evaluations.append(evaluation)

        assessments: list[MoveAssessment] = []

        for index, move_uci in enumerate(
            game.moves_uci
        ):
            before_board = boards[index]

            mover = before_board.turn

            mover_name: Literal["white", "black"] = (
                "white"
                if mover == chess.WHITE
                else "black"
            )

            before = evaluation_for_color(
                evaluations[index],
                mover,
            )

            after = evaluation_for_color(
                evaluations[index + 1],
                mover,
            )

            (
                classification,
                centipawn_loss,
                played_best,
                explanation,
            ) = classify_move_quality(
                before=before,
                after=after,
                move_uci=move_uci,
                mover=mover,
                thresholds=self.thresholds,
            )

            assessments.append(
                MoveAssessment(
                    ply=index + 1,
                    move_number=before_board.fullmove_number,
                    mover=mover_name,
                    move_uci=move_uci,
                    move_san=game.moves_san[index],
                    fen_before=before_board.fen(),
                    fen_after=boards[index + 1].fen(),
                    best_move_uci=before.best_move_uci,
                    played_best_move=played_best,
                    classification=classification,
                    centipawn_loss=centipawn_loss,
                    evaluation_before=before,
                    evaluation_after=after,
                    explanation=explanation,
                )
            )

        completed = tuple(assessments)

        return GameMistakeReport(
            game_sha256=game.pgn_sha256,
            total_plies=game.ply_count,
            positions_evaluated=len(evaluations),
            white=build_player_stats(
                completed,
                "white",
            ),
            black=build_player_stats(
                completed,
                "black",
            ),
            moves=completed,
        )
