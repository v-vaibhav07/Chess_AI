
"""
ChessDNA AI — Stockfish Analysis Service
========================================

Chess engine integration using python-chess and UCI.

Features:
- Stockfish process management
- Configurable search depth and time limit
- Configurable engine threads and hash memory
- White/black evaluation normalization
- Best-move and principal-variation extraction
- Centipawn loss calculation
- Forced-mate detection
- Terminal position handling
- Thread-safe access to one engine process
- Safe resource cleanup and sanitized errors

Important:
    A centipawn evaluation measures position quality,
    not a player's actual probability of winning.

    Mate scores are not treated as centipawn values.

    This service is synchronous. Async FastAPI routes
    must invoke CPU/blocking engine work through a
    worker thread or a dedicated background worker.

No database access is performed here.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import chess
import chess.engine


logger = logging.getLogger("chessdna.engine")


# ============================================================
# Exceptions
# ============================================================

class StockfishError(RuntimeError):
    """Base exception for chess engine failures."""


class StockfishUnavailable(StockfishError):
    """The Stockfish executable or process is unavailable."""


class StockfishAnalysisError(StockfishError):
    """The chess engine could not evaluate a position."""


class InvalidChessPosition(ValueError):
    """A position or move is invalid for standard chess."""


# ============================================================
# Configuration
# ============================================================

@dataclass(frozen=True, slots=True)
class StockfishConfig:
    """
    Resource limits for a single Stockfish process.

    executable:
        Absolute path to Stockfish or executable name
        available through the operating system PATH.
    """

    executable: str = "stockfish"
    depth: int = 12
    time_limit_seconds: float = 0.35
    threads: int = 1
    hash_mb: int = 32
    startup_timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.executable, str)
            or not self.executable.strip()
        ):
            raise ValueError(
                "Stockfish executable must be specified."
            )

        for name, minimum, maximum in (
            ("depth", 1, 30),
            ("threads", 1, 8),
            ("hash_mb", 1, 1024),
        ):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise ValueError(
                    f"{name} must be between "
                    f"{minimum} and {maximum}."
                )

        for name, minimum, maximum in (
            ("time_limit_seconds", 0.05, 5.0),
            ("startup_timeout_seconds", 1.0, 30.0),
        ):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not minimum <= value <= maximum
            ):
                raise ValueError(
                    f"{name} must be between "
                    f"{minimum} and {maximum}."
                )


# ============================================================
# Evaluation Results
# ============================================================

@dataclass(frozen=True, slots=True)
class PositionEvaluation:
    """Engine evaluation from one specified perspective."""

    fen: str
    perspective: str

    # Positive centipawns mean an advantage for
    # the specified perspective.
    centipawns: int | None

    # Positive mate_in: perspective can force mate.
    # Negative mate_in: perspective faces forced mate.
    # Zero: the board is already checkmate.
    mate_in: int | None

    mate_winner: str | None

    best_move_uci: str | None
    principal_variation_uci: tuple[str, ...]

    depth: int
    terminal: bool


@dataclass(frozen=True, slots=True)
class MoveEvaluation:
    """Evaluation of one actual played move."""

    move_uci: str
    move_san: str
    mover: str

    before: PositionEvaluation
    after: PositionEvaluation

    best_move_uci: str | None
    played_best_move: bool | None

    # None when either evaluation involves mate.
    centipawn_loss: int | None


# ============================================================
# Helpers
# ============================================================

def color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def validated_board(
    position: chess.Board | str,
) -> chess.Board:
    """
    Build an independent, valid standard chess board.

    Never modify a board supplied by the caller.
    """

    if isinstance(position, chess.Board):
        board = position.copy(stack=True)

    elif isinstance(position, str):
        try:
            board = chess.Board(position)
        except ValueError as exc:
            raise InvalidChessPosition(
                "Invalid chess FEN."
            ) from exc

    else:
        raise InvalidChessPosition(
            "Expected a chess.Board or FEN string."
        )

    if not board.is_valid():
        raise InvalidChessPosition(
            "The chess position is not legal."
        )

    return board


# ============================================================
# Stockfish Service
# ============================================================

class StockfishService:
    """
    Reusable Stockfish engine service.

    Example:

        with StockfishService() as engine:
            result = engine.analyze_position(
                chess.Board()
            )

    Do not share a single service across unrelated
    processes. Thread access within one process is
    serialized by an RLock.
    """

    def __init__(
        self,
        config: StockfishConfig | None = None,
    ) -> None:
        self.config = config or StockfishConfig()

        self._engine: chess.engine.SimpleEngine | None = None
        self._lock = RLock()

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def start(self) -> None:
        """Start and configure one UCI engine process."""

        with self._lock:
            if self._engine is not None:
                return

            executable = shutil.which(
                self.config.executable
            )

            if executable is None:
                candidate = Path(self.config.executable)

                if candidate.is_file():
                    executable = str(candidate.resolve())

            if executable is None:
                raise StockfishUnavailable(
                    "Stockfish executable not found. "
                    "Install Stockfish or configure "
                    "its executable path."
                )

            started = None

            try:
                # A one-element command list preserves
                # executable paths containing spaces.
                started = chess.engine.SimpleEngine.popen_uci(
                    [executable],
                    timeout=self.config.startup_timeout_seconds,
                )

                options: dict[str, int] = {}

                if "Threads" in started.options:
                    options["Threads"] = self.config.threads

                if "Hash" in started.options:
                    options["Hash"] = self.config.hash_mb

                if options:
                    started.configure(options)

                self._engine = started

            except Exception as exc:
                if started is not None:
                    try:
                        started.quit()
                    except Exception:
                        pass

                logger.warning(
                    "Stockfish startup failed | error_type=%s",
                    type(exc).__name__,
                )

                raise StockfishUnavailable(
                    "Stockfish could not be started. "
                    "Check the executable and architecture."
                ) from exc

    def close(self) -> None:
        """Release the UCI engine process."""

        with self._lock:
            engine = self._engine
            self._engine = None

            if engine is None:
                return

            try:
                engine.quit()
            except Exception as exc:
                logger.warning(
                    "Stockfish shutdown failed | error_type=%s",
                    type(exc).__name__,
                )

    def __enter__(self) -> StockfishService:
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()

    # --------------------------------------------------------
    # Position Analysis
    # --------------------------------------------------------

    def analyze_position(
        self,
        position: chess.Board | str,
        *,
        perspective: chess.Color | None = None,
    ) -> PositionEvaluation:
        """
        Evaluate a position from the requested color.

        By default, the perspective is the side to move.

        For move-quality comparisons, specify the
        same player's color before AND after the move.
        """

        board = validated_board(position)

        color = (
            board.turn
            if perspective is None
            else perspective
        )

        if not isinstance(color, bool):
            raise ValueError(
                "Perspective must be chess.WHITE or chess.BLACK."
            )

        with self._lock:
            if self._engine is None:
                raise StockfishUnavailable(
                    "Stockfish is not running. "
                    "Call start() or use a with block."
                )

            # Terminal positions need no engine search.
            if board.is_game_over(claim_draw=False):
                if board.is_checkmate():
                    return PositionEvaluation(
                        fen=board.fen(),
                        perspective=color_name(color),
                        centipawns=None,
                        mate_in=0,
                        mate_winner=color_name(
                            not board.turn
                        ),
                        best_move_uci=None,
                        principal_variation_uci=(),
                        depth=0,
                        terminal=True,
                    )

                return PositionEvaluation(
                    fen=board.fen(),
                    perspective=color_name(color),
                    centipawns=0,
                    mate_in=None,
                    mate_winner=None,
                    best_move_uci=None,
                    principal_variation_uci=(),
                    depth=0,
                    terminal=True,
                )

            try:
                info = self._engine.analyse(
                    board,
                    chess.engine.Limit(
                        depth=self.config.depth,
                        time=self.config.time_limit_seconds,
                    ),
                    info=(
                        chess.engine.INFO_SCORE
                        | chess.engine.INFO_PV
                    ),
                )

            except Exception as exc:
                logger.warning(
                    "Stockfish analysis failed | error_type=%s",
                    type(exc).__name__,
                )

                raise StockfishAnalysisError(
                    "The chess engine could not analyze "
                    "this position."
                ) from exc

            score = info.get("score")

            if not isinstance(
                score,
                chess.engine.PovScore,
            ):
                raise StockfishAnalysisError(
                    "Stockfish did not return a valid score."
                )

            # Normalize to the player's perspective.
            pov_score = score.pov(color)

            centipawns = pov_score.score()
            mate_in = pov_score.mate()

            mate_winner = None

            if mate_in is not None:
                if mate_in > 0:
                    mate_winner = color_name(color)
                elif mate_in < 0:
                    mate_winner = color_name(not color)

            # Validate the PV before displaying moves.
            variation: list[str] = []
            pv_board = board.copy(stack=False)

            for move in (info.get("pv") or [])[:12]:
                if (
                    not isinstance(move, chess.Move)
                    or not pv_board.is_legal(move)
                ):
                    break

                variation.append(move.uci())
                pv_board.push(move)

            reported_depth = info.get("depth", 0)

            if (
                not isinstance(reported_depth, int)
                or reported_depth < 0
            ):
                reported_depth = 0

            return PositionEvaluation(
                fen=board.fen(),
                perspective=color_name(color),
                centipawns=centipawns,
                mate_in=mate_in,
                mate_winner=mate_winner,
                best_move_uci=(
                    variation[0]
                    if variation
                    else None
                ),
                principal_variation_uci=tuple(variation),
                depth=reported_depth,
                terminal=False,
            )

    # --------------------------------------------------------
    # Move Quality Analysis
    # --------------------------------------------------------

    def analyze_move(
        self,
        position: chess.Board | str,
        move: chess.Move | str,
    ) -> MoveEvaluation:
        """
        Evaluate the quality of one played move.

        Formula for ordinary centipawn positions:

            CPL = max(0, evaluation_before
                         - evaluation_after)

        Both evaluations are from the mover's
        perspective.

        If either position has a forced-mate score,
        centipawn_loss is None. Mate sequences need
        separate classification logic.
        """

        board = validated_board(position)

        if isinstance(move, str):
            try:
                chess_move = chess.Move.from_uci(move)
            except ValueError as exc:
                raise InvalidChessPosition(
                    "Invalid UCI move."
                ) from exc

        elif isinstance(move, chess.Move):
            chess_move = move

        else:
            raise InvalidChessPosition(
                "Move must be a chess.Move or UCI string."
            )

        if not board.is_legal(chess_move):
            raise InvalidChessPosition(
                "The requested chess move is illegal."
            )

        mover = board.turn
        san = board.san(chess_move)

        with self._lock:
            before = self.analyze_position(
                board,
                perspective=mover,
            )

            after_board = board.copy(stack=True)
            after_board.push(chess_move)

            after = self.analyze_position(
                after_board,
                perspective=mover,
            )

            if (
                before.centipawns is None
                or after.centipawns is None
            ):
                centipawn_loss = None

            else:
                centipawn_loss = max(
                    0,
                    before.centipawns - after.centipawns,
                )

            best_move = before.best_move_uci

            return MoveEvaluation(
                move_uci=chess_move.uci(),
                move_san=san,
                mover=color_name(mover),
                before=before,
                after=after,
                best_move_uci=best_move,
                played_best_move=(
                    chess_move.uci() == best_move
                    if best_move is not None
                    else None
                ),
                centipawn_loss=centipawn_loss,
            )
