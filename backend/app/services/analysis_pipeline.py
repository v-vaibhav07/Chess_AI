
"""
ChessDNA AI — Integrated Analysis Pipeline
==========================================

Connects:
    PGN Parser
        -> Position Feature Extraction
        -> Stockfish Move Evaluation
        -> Mistake Detection
        -> Decision Fingerprint Clustering

Features:
- Analyze single or multiple PGN games
- Identify the target player in each game's headers
- Support games played as White or Black
- Validate all games before engine analysis
- Reject duplicate games within a batch
- Enforce analysis resource limits
- Reuse one externally managed Stockfish engine
- Produce evidence-backed recurring weakness reports
- Export versioned, JSON-compatible analysis results

This module does not:
- Open database connections
- Modify Supabase records
- Start background workers
- Automatically launch or stop Stockfish

The caller manages the engine lifecycle.

PGN player names are labels, not authentication
proof. API authorization must be enforced separately.
"""

from __future__ import annotations

import unicodedata
from dataclasses import (
    asdict,
    dataclass,
    field,
)
from typing import Sequence

from app.services.chess_engine import (
    InvalidChessPosition,
    StockfishService,
)
from app.services.mistake_detector import (
    GameMistakeReport,
    MistakeDetector,
    MistakeThresholds,
)
from app.services.pattern_clustering import (
    DecisionFingerprint,
    GamePatternInput,
    PatternClusterer,
    PatternClusteringConfig,
    PlayerColor,
)
from app.services.pgn_parser import (
    PGNImportLimits,
    ParsedGame,
    parse_pgn,
)
from app.services.position_features import (
    PositionFeatureError,
    PositionFeatures,
    extract_game_position_features,
)


SCHEMA_VERSION = "chessdna.analysis.v1"


# ============================================================
# Exceptions
# ============================================================

class AnalysisPipelineError(ValueError):
    """Invalid analysis input or inconsistent game data."""


class PlayerIdentificationError(AnalysisPipelineError):
    """The target player cannot be identified reliably."""


class AnalysisBudgetError(AnalysisPipelineError):
    """The batch exceeds configured analysis limits."""


# ============================================================
# Resource Configuration
# ============================================================

@dataclass(frozen=True, slots=True)
class AnalysisPipelineConfig:
    """
    Limits for one synchronous analysis batch.

    Stockfish can consume significant CPU time.
    These limits bound work submitted to the pipeline.

    In the future, large analyses will run in
    authenticated background worker jobs.
    """

    max_games: int = 20
    max_plies_per_game: int = 200
    max_total_positions: int = 500
    max_pgn_bytes: int = 2_000_000

    mistake_thresholds: MistakeThresholds = field(
        default_factory=MistakeThresholds
    )

    pattern_config: PatternClusteringConfig = field(
        default_factory=PatternClusteringConfig
    )

    def __post_init__(self) -> None:
        bounds = {
            "max_games": (1, 100),
            "max_plies_per_game": (1, 1000),
            "max_total_positions": (2, 5000),
            "max_pgn_bytes": (1, 5_000_000),
        }

        for name, (minimum, maximum) in bounds.items():
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise ValueError(
                    f"{name} must be an integer "
                    f"between {minimum} and {maximum}."
                )

        if not isinstance(
            self.mistake_thresholds,
            MistakeThresholds,
        ):
            raise TypeError(
                "mistake_thresholds must be "
                "a MistakeThresholds instance."
            )

        if not isinstance(
            self.pattern_config,
            PatternClusteringConfig,
        ):
            raise TypeError(
                "pattern_config must be "
                "a PatternClusteringConfig instance."
            )


# ============================================================
# Player Identification
# ============================================================

def normalize_player_name(name: str) -> str:
    """
    Normalize a PGN player label for exact matching.

    Case and surrounding whitespace are ignored.

    This does not verify that the person uploading
    a game owns the named chess account.
    """

    if not isinstance(name, str):
        raise PlayerIdentificationError(
            "Player name must be a string."
        )

    normalized = unicodedata.normalize(
        "NFKC",
        name,
    )

    normalized = " ".join(
        normalized.split()
    ).casefold()

    if not normalized or len(normalized) > 100:
        raise PlayerIdentificationError(
            "Player name must contain 1–100 characters."
        )

    return normalized


def resolve_player_color(
    game: ParsedGame,
    player_name: str,
) -> PlayerColor:
    """
    Identify which color the target player used.

    Both colors matching is ambiguous and rejected.

    No fuzzy name matching is performed.
    """

    target = normalize_player_name(player_name)

    white = (
        normalize_player_name(game.white_player)
        if game.white_player
        else None
    )

    black = (
        normalize_player_name(game.black_player)
        if game.black_player
        else None
    )

    matches_white = white == target
    matches_black = black == target

    if matches_white and matches_black:
        raise PlayerIdentificationError(
            f"Game {game.game_number}: the player "
            "appears as both White and Black."
        )

    if matches_white:
        return "white"

    if matches_black:
        return "black"

    raise PlayerIdentificationError(
        f"Game {game.game_number}: the requested "
        "player is not identified in the PGN headers."
    )


# ============================================================
# Analyzed Game
# ============================================================

@dataclass(frozen=True, slots=True)
class AnalyzedGame:
    """One fully processed game."""

    parsed_game: ParsedGame
    player_color: PlayerColor

    mistake_report: GameMistakeReport

    position_features: tuple[
        PositionFeatures,
        ...,
    ]

    def to_pattern_input(self) -> GamePatternInput:
        """Convert this game into clustering input."""

        return GamePatternInput(
            report=self.mistake_report,
            positions=self.position_features,
            player_color=self.player_color,
        )


# ============================================================
# Complete Analysis Result
# ============================================================

@dataclass(frozen=True, slots=True)
class AnalysisPipelineResult:
    """
    Entire analysis result for one named chess player.

    The result is in-memory only until a caller
    explicitly persists it.
    """

    player_name: str

    games: tuple[AnalyzedGame, ...]

    fingerprint: DecisionFingerprint

    @property
    def total_plies(self) -> int:
        return sum(
            game.parsed_game.ply_count
            for game in self.games
        )

    @property
    def total_positions_evaluated(self) -> int:
        return sum(
            game.mistake_report.positions_evaluated
            for game in self.games
        )

    def to_storage_payload(self) -> dict:
        """
        Export a versioned JSON-compatible result.

        Intended for future PostgreSQL JSONB storage.

        PGN text remains in the existing chess_games
        table; the analysis payload references each
        game through its SHA-256 fingerprint.

        This method performs no database operations.
        """

        game_records = []

        for analyzed in self.games:
            parsed = analyzed.parsed_game
            report = analyzed.mistake_report

            move_records = []

            for move in report.moves:
                # Position before the current move.
                position = analyzed.position_features[
                    move.ply - 1
                ]

                move_records.append({
                    "ply": move.ply,
                    "move_number": move.move_number,
                    "mover": move.mover,
                    "move_uci": move.move_uci,
                    "move_san": move.move_san,
                    "classification": move.classification,
                    "centipawn_loss": move.centipawn_loss,
                    "best_move_uci": move.best_move_uci,
                    "played_best_move": move.played_best_move,
                    "explanation": move.explanation,
                    "fen_before": move.fen_before,
                    "fen_after": move.fen_after,
                    "evaluation_before": {
                        "centipawns": (
                            move.evaluation_before.centipawns
                        ),
                        "mate_in": (
                            move.evaluation_before.mate_in
                        ),
                        "mate_winner": (
                            move.evaluation_before.mate_winner
                        ),
                    },
                    "evaluation_after": {
                        "centipawns": (
                            move.evaluation_after.centipawns
                        ),
                        "mate_in": (
                            move.evaluation_after.mate_in
                        ),
                        "mate_winner": (
                            move.evaluation_after.mate_winner
                        ),
                    },
                    "position_features": (
                        position.to_numeric_features()
                    ),
                })

            game_records.append({
                "pgn_sha256": parsed.pgn_sha256,
                "player_color": analyzed.player_color,
                "white_player": parsed.white_player,
                "black_player": parsed.black_player,
                "result": parsed.result,
                "played_on": (
                    parsed.played_on.isoformat()
                    if parsed.played_on
                    else None
                ),
                "ply_count": parsed.ply_count,
                "positions_evaluated": (
                    report.positions_evaluated
                ),
                "white_statistics": asdict(
                    report.white
                ),
                "black_statistics": asdict(
                    report.black
                ),
                "moves": move_records,
            })

        patterns = []

        for pattern in self.fingerprint.patterns:
            patterns.append({
                "pattern_id": pattern.pattern_id,
                "label": pattern.label,
                "opportunities": pattern.opportunities,
                "mistakes": pattern.mistakes,
                "distinct_games": pattern.distinct_games,
                "mistake_rate": pattern.mistake_rate,
                "adjusted_mistake_rate": (
                    pattern.adjusted_mistake_rate
                ),
                "baseline_mistake_rate": (
                    pattern.baseline_mistake_rate
                ),
                "risk_lift": pattern.risk_lift,
                "wilson_lower_bound": (
                    pattern.wilson_lower_bound
                ),
                "recommendation": pattern.recommendation,
                "evidence": [
                    asdict(item)
                    for item in pattern.evidence
                ],
            })

        return {
            "schema_version": SCHEMA_VERSION,
            "player_name": self.player_name,
            "summary": {
                "analyzed_games": len(self.games),
                "total_plies": self.total_plies,
                "total_positions_evaluated": (
                    self.total_positions_evaluated
                ),
                "decision_opportunities": (
                    self.fingerprint.evaluated_opportunities
                ),
                "mistake_count": (
                    self.fingerprint.mistake_count
                ),
                "baseline_mistake_rate": (
                    self.fingerprint.baseline_mistake_rate
                ),
            },
            "games": game_records,
            "decision_fingerprint": {
                "status": self.fingerprint.status,
                "clusters_evaluated": (
                    self.fingerprint.clusters_evaluated
                ),
                "message": self.fingerprint.message,
                "patterns": patterns,
            },
        }


# ============================================================
# Analysis Orchestrator
# ============================================================

class ChessAnalysisPipeline:
    """
    Coordinate the complete ChessDNA analysis process.

    Example:

        with StockfishService(config) as engine:
            pipeline = ChessAnalysisPipeline(engine)
            result = pipeline.analyze_pgn(
                pgn_data,
                player_name="Alice",
            )

    The engine must already be running.

    This class does not start or shut down Stockfish.
    """

    def __init__(
        self,
        engine: StockfishService,
        *,
        config: AnalysisPipelineConfig | None = None,
    ) -> None:
        self.engine = engine

        self.config = (
            config or AnalysisPipelineConfig()
        )

        self.mistake_detector = MistakeDetector(
            engine,
            thresholds=self.config.mistake_thresholds,
            max_plies=self.config.max_plies_per_game,
        )

        self.pattern_clusterer = PatternClusterer(
            self.config.pattern_config
        )

    # --------------------------------------------------------
    # Parse and Analyze PGN
    # --------------------------------------------------------

    def analyze_pgn(
        self,
        content: bytes | str,
        *,
        player_name: str,
    ) -> AnalysisPipelineResult:
        """
        Parse PGN and analyze every game.

        Resource limits apply before Stockfish search.
        """

        limits = PGNImportLimits(
            max_bytes=self.config.max_pgn_bytes,
            max_games=self.config.max_games,
            max_plies_per_game=(
                self.config.max_plies_per_game
            ),
        )

        games = parse_pgn(
            content,
            limits=limits,
        )

        return self.analyze_games(
            games,
            player_name=player_name,
        )

    # --------------------------------------------------------
    # Analyze Already Parsed Games
    # --------------------------------------------------------

    def analyze_games(
        self,
        games: Sequence[ParsedGame],
        *,
        player_name: str,
    ) -> AnalysisPipelineResult:
        """
        Analyze an existing collection of parsed games.

        Stage 1:
            Validate all games and player identities.

        Stage 2:
            Verify every position history.

        Stage 3:
            Evaluate games using the supplied engine.

        Stage 4:
            Find recurring decision patterns.

        Stage 5:
            Return a structured analysis result.

        No partial result is returned if any stage fails.
        """

        normalized_name = normalize_player_name(
            player_name
        )

        if not isinstance(games, (list, tuple)):
            raise AnalysisPipelineError(
                "Games must be supplied as a list or tuple."
            )

        if not games:
            raise AnalysisPipelineError(
                "At least one chess game is required."
            )

        if len(games) > self.config.max_games:
            raise AnalysisBudgetError(
                "Too many games in the analysis batch."
            )

        prepared: list[
            tuple[
                ParsedGame,
                PlayerColor,
                tuple[PositionFeatures, ...],
            ]
        ] = []

        seen_hashes: set[str] = set()
        total_positions = 0

        # Validate the COMPLETE batch before calling
        # the expensive Stockfish engine.
        for game in games:
            if not isinstance(game, ParsedGame):
                raise AnalysisPipelineError(
                    "Expected validated ParsedGame objects."
                )

            if (
                game.ply_count < 1
                or game.ply_count
                > self.config.max_plies_per_game
            ):
                raise AnalysisBudgetError(
                    "A game exceeds the analysis move limit."
                )

            if (
                not game.pgn_sha256
                or game.pgn_sha256 in seen_hashes
            ):
                raise AnalysisPipelineError(
                    "Duplicate or missing game fingerprint."
                )

            seen_hashes.add(game.pgn_sha256)

            player_color = resolve_player_color(
                game,
                normalized_name,
            )

            total_positions += game.ply_count + 1

            if (
                total_positions
                > self.config.max_total_positions
            ):
                raise AnalysisBudgetError(
                    "The analysis batch exceeds its "
                    "position evaluation budget."
                )

            try:
                features = extract_game_position_features(
                    game
                )

            except (
                PositionFeatureError,
                InvalidChessPosition,
            ) as exc:
                raise AnalysisPipelineError(
                    "A game has inconsistent "
                    "chess position history."
                ) from exc

            prepared.append((
                game,
                player_color,
                features,
            ))

        # Expensive engine work starts only after
        # every game has passed validation.
        analyzed_games: list[AnalyzedGame] = []

        for game, player_color, features in prepared:
            report = self.mistake_detector.analyze_game(
                game
            )

            if (
                report.total_plies != game.ply_count
                or report.positions_evaluated
                != len(features)
            ):
                raise AnalysisPipelineError(
                    "Analysis result and position "
                    "history are inconsistent."
                )

            analyzed_games.append(
                AnalyzedGame(
                    parsed_game=game,
                    player_color=player_color,
                    mistake_report=report,
                    position_features=features,
                )
            )

        # Cluster all evaluated player decision
        # opportunities across the complete batch.
        fingerprint = self.pattern_clusterer.analyze(
            [
                analyzed.to_pattern_input()
                for analyzed in analyzed_games
            ]
        )

        return AnalysisPipelineResult(
            player_name=normalized_name,
            games=tuple(analyzed_games),
            fingerprint=fingerprint,
        )


# ============================================================
# End of Integrated Analysis Pipeline
# ============================================================
