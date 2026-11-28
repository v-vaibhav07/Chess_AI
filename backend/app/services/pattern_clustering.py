
"""
ChessDNA AI — Decision Fingerprint Pattern Clustering
=====================================================

Discover recurring weak decision contexts across games.

Pipeline:
1. Match position features to move assessments.
2. Select moves belonging to the target player.
3. Convert positions into player-relative features.
4. Cluster ALL evaluated decision opportunities.
5. Measure mistakes within each cluster.
6. Compare cluster risk against the player's baseline.
7. Apply sample-size and uncertainty safeguards.
8. Produce interpretable coaching recommendations.

Why cluster all opportunities?
    Clustering only mistakes would not tell us how
    frequently mistakes occur in that situation.

A "failure" means a move classified as a mistake or
blunder by the preceding MistakeDetector service.

This is exploratory pattern discovery, not a
statistically validated claim about player ability.

No database connections, external API calls,
LLMs, or Stockfish searches occur in this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.cluster import KMeans

from app.services.mistake_detector import (
    GameMistakeReport,
    MoveAssessment,
)
from app.services.position_features import (
    PositionFeatures,
)


PlayerColor = Literal["white", "black"]

ReportStatus = Literal[
    "insufficient_data",
    "no_elevated_risk",
    "patterns_detected",
]

FAILURE_LABELS = frozenset({
    "mistake",
    "blunder",
})


# ============================================================
# Exceptions
# ============================================================

class PatternClusteringError(ValueError):
    """Invalid or inconsistent clustering input."""


# ============================================================
# Configuration
# ============================================================

@dataclass(frozen=True, slots=True)
class PatternClusteringConfig:
    """
    Conservative defaults for recurring weakness discovery.

    n_clusters:
        Maximum number of K-means position clusters.

    min_positions:
        Minimum evaluated decisions per reported pattern.

    min_distinct_games:
        A pattern must recur across separate games.

    min_mistakes:
        Minimum mistakes/blunders within a cluster.

    min_risk_lift:
        Minimum smoothed mistake-rate advantage
        over the player's overall mistake rate.

    prior_strength:
        Number of baseline-equivalent observations
        used for shrinkage toward the global rate.

    max_observations:
        Upper bound on analyzed player decisions.
    """

    n_clusters: int = 3
    min_positions: int = 8
    min_distinct_games: int = 3
    min_mistakes: int = 3

    min_risk_lift: float = 0.12
    prior_strength: float = 6.0

    max_observations: int = 25_000
    random_state: int = 42

    def __post_init__(self) -> None:
        bounds = {
            "n_clusters": (1, 12),
            "min_positions": (2, 1000),
            "min_distinct_games": (2, 1000),
            "min_mistakes": (1, 1000),
            "max_observations": (10, 100_000),
            "random_state": (0, 2_147_483_647),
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

        if (
            not math.isfinite(self.min_risk_lift)
            or not 0 <= self.min_risk_lift <= 1
        ):
            raise ValueError(
                "min_risk_lift must be between 0 and 1."
            )

        if (
            not math.isfinite(self.prior_strength)
            or not 0 <= self.prior_strength <= 100
        ):
            raise ValueError(
                "prior_strength must be between 0 and 100."
            )


# ============================================================
# Input
# ============================================================

@dataclass(frozen=True, slots=True)
class GamePatternInput:
    """
    An analyzed game with matching position features.

    player_color is the color of the person whose
    decision fingerprint we are building.

    Different games may use different player colors.

    positions[0] is the initial board.
    positions[n] is the board after n half-moves.
    """

    report: GameMistakeReport
    positions: tuple[PositionFeatures, ...]
    player_color: PlayerColor

    def __post_init__(self) -> None:
        if self.player_color not in ("white", "black"):
            raise PatternClusteringError(
                "player_color must be white or black."
            )


# ============================================================
# Observations
# ============================================================

@dataclass(frozen=True, slots=True)
class DecisionObservation:
    """One evaluated opportunity for the target player."""

    game_sha256: str
    ply: int

    move_san: str
    classification: str
    centipawn_loss: int | None

    is_failure: bool

    features: PositionFeatures
    vector: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PatternEvidence:
    """One concrete move supporting a reported weakness."""

    game_sha256_prefix: str
    ply: int
    move_san: str
    classification: str
    centipawn_loss: int | None


# ============================================================
# Output
# ============================================================

@dataclass(frozen=True, slots=True)
class WeaknessPattern:
    """
    A recurring high-risk cluster.

    risk_lift is the smoothed cluster mistake rate
    minus the overall player mistake rate.

    wilson_lower_bound is a descriptive uncertainty
    measure; it does not correct for selecting
    clusters and testing multiple patterns.
    """

    pattern_id: str
    label: str

    opportunities: int
    mistakes: int
    distinct_games: int

    mistake_rate: float
    adjusted_mistake_rate: float

    baseline_mistake_rate: float
    risk_lift: float

    wilson_lower_bound: float

    recommendation: str
    evidence: tuple[PatternEvidence, ...]


@dataclass(frozen=True, slots=True)
class DecisionFingerprint:
    """Aggregated decision-pattern analysis result."""

    status: ReportStatus

    analyzed_games: int
    evaluated_opportunities: int
    mistake_count: int

    baseline_mistake_rate: float
    clusters_evaluated: int

    patterns: tuple[WeaknessPattern, ...]

    message: str


# ============================================================
# Player-Relative Feature Encoding
# ============================================================

def encode_decision_context(
    features: PositionFeatures,
    player_color: PlayerColor,
) -> tuple[float, ...]:
    """
    Convert a position into a fixed-size numeric vector.

    Every dimension uses a fixed scale so its meaning
    stays consistent across separately analyzed users.

    Large values are clipped to prevent one extreme
    measurement dominating Euclidean distance.

    The same feature order must be used for every game.
    """

    if features.side_to_move != player_color:
        raise PatternClusteringError(
            "Decision position does not match "
            "the specified player's turn."
        )

    own = (
        features.white
        if player_color == "white"
        else features.black
    )

    opponent = (
        features.black
        if player_color == "white"
        else features.white
    )

    own_material = (
        features.material_balance_cp
        if player_color == "white"
        else -features.material_balance_cp
    )

    material_disadvantage = max(
        0,
        -own_material,
    )

    weak_pawns = (
        own.isolated_pawns + own.doubled_pawns
    )

    center_disadvantage = max(
        0,
        opponent.center_control_squares
        - own.center_control_squares,
    )

    return (
        2.0 * float(features.game_phase == "opening"),
        2.0 * float(features.game_phase == "middlegame"),
        2.0 * float(features.game_phase == "endgame"),
        1.5 * float(features.in_check),
        min(own.king_zone_attacked_squares / 3.0, 3.0),
        min(own.attacked_undefended_pieces / 2.0, 3.0),
        min(own.pinned_pieces / 2.0, 3.0),
        min(weak_pawns / 3.0, 3.0),
        min(own.passed_pawns / 3.0, 3.0),
        min(material_disadvantage / 800.0, 3.0),
        min(center_disadvantage / 2.0, 2.0),
        min(features.capture_move_count / 5.0, 3.0),
        min(features.checking_move_count / 3.0, 3.0),
    )


# ============================================================
# Input Validation
# ============================================================

def extract_observations(
    games: list[GamePatternInput]
    | tuple[GamePatternInput, ...],
    *,
    max_observations: int = 25_000,
) -> tuple[DecisionObservation, ...]:
    """
    Validate all analysis inputs and extract decisions.

    Unscored moves are excluded because they do not
    provide a reliable success/failure observation.

    Exact duplicate game fingerprints are rejected to
    avoid double-counting imported game data.
    """

    observations: list[DecisionObservation] = []

    seen_games: set[str] = set()

    for item in games:
        if not isinstance(item, GamePatternInput):
            raise PatternClusteringError(
                "Expected GamePatternInput objects."
            )

        report = item.report

        if not isinstance(report, GameMistakeReport):
            raise PatternClusteringError(
                "Expected a GameMistakeReport."
            )

        game_id = report.game_sha256

        if not game_id or game_id in seen_games:
            raise PatternClusteringError(
                "Empty or repeated game fingerprint."
            )

        seen_games.add(game_id)

        if (
            report.total_plies != len(report.moves)
            or len(item.positions)
            != report.total_plies + 1
        ):
            raise PatternClusteringError(
                "Move and position counts disagree."
            )

        for index, move in enumerate(report.moves):
            position = item.positions[index]
            following = item.positions[index + 1]

            if (
                move.ply != index + 1
                or move.fen_before != position.fen
                or move.fen_after != following.fen
                or move.mover != position.side_to_move
            ):
                raise PatternClusteringError(
                    "Move assessments and position "
                    "features are misaligned."
                )

            if move.mover != item.player_color:
                continue

            if move.classification == "unscored":
                continue

            vector = encode_decision_context(
                position,
                item.player_color,
            )

            observations.append(
                DecisionObservation(
                    game_sha256=game_id,
                    ply=move.ply,
                    move_san=move.move_san,
                    classification=move.classification,
                    centipawn_loss=move.centipawn_loss,
                    is_failure=(
                        move.classification
                        in FAILURE_LABELS
                    ),
                    features=position,
                    vector=vector,
                )
            )

            if len(observations) > max_observations:
                raise PatternClusteringError(
                    "Too many decision observations."
                )

    return tuple(observations)


# ============================================================
# Uncertainty
# ============================================================

def wilson_lower_bound(
    failures: int,
    opportunities: int,
    z: float = 1.96,
) -> float:
    """
    Compute the Wilson lower confidence bound
    for an observed binary failure rate.

    z=1.96 corresponds to an approximate 95%
    interval under ordinary sampling assumptions.

    Here it is used as a conservative descriptive
    filter, not a formal post-clustering inference.
    """

    if opportunities <= 0:
        return 0.0

    if not 0 <= failures <= opportunities:
        raise ValueError(
            "Invalid failure and opportunity counts."
        )

    p = failures / opportunities
    z_squared = z * z

    denominator = 1 + z_squared / opportunities

    center = (
        p
        + z_squared / (2 * opportunities)
    )

    margin = z * math.sqrt(
        (
            p * (1 - p)
            + z_squared / (4 * opportunities)
        )
        / opportunities
    )

    return max(
        0.0,
        (center - margin) / denominator,
    )


# ============================================================
# Cluster Interpretation
# ============================================================

def describe_context(
    observations: list[DecisionObservation],
    player_color: PlayerColor,
) -> tuple[str, str]:
    """Choose an interpretable label and training focus."""

    own_sides = [
        (
            item.features.white
            if player_color == "white"
            else item.features.black
        )
        for item in observations
    ]

    count = len(observations)

    mean_king_exposure = sum(
        side.king_zone_attacked_squares
        for side in own_sides
    ) / count

    mean_hanging = sum(
        side.attacked_undefended_pieces
        for side in own_sides
    ) / count

    mean_pinned = sum(
        side.pinned_pieces
        for side in own_sides
    ) / count

    mean_weak_pawns = sum(
        side.isolated_pawns + side.doubled_pawns
        for side in own_sides
    ) / count

    endgame_fraction = sum(
        item.features.game_phase == "endgame"
        for item in observations
    ) / count

    opening_fraction = sum(
        item.features.game_phase == "opening"
        for item in observations
    ) / count

    if mean_king_exposure >= 2:
        return (
            "King safety under pressure",
            "Practice defensive calculation, "
            "forcing checks, and king safety.",
        )

    if mean_hanging >= 1:
        return (
            "Undefended-piece awareness",
            "Practice identifying attacked pieces "
            "and checking whether they are defended.",
        )

    if mean_pinned >= 0.5:
        return (
            "Pinned-piece decisions",
            "Practice recognizing absolute pins "
            "before calculating exchanges.",
        )

    if mean_weak_pawns >= 1.5:
        return (
            "Pawn-structure decisions",
            "Practice evaluating isolated and doubled "
            "pawns before choosing pawn moves.",
        )

    if endgame_fraction >= 0.6:
        return (
            "Endgame decisions",
            "Practice endgame calculation and "
            "piece coordination.",
        )

    if opening_fraction >= 0.6:
        return (
            "Opening decisions",
            "Practice opening development and "
            "early tactical awareness.",
        )

    return (
        "Middlegame calculation",
        "Practice evaluating candidate moves "
        "and checking tactical replies.",
    )


# ============================================================
# Decision Fingerprint Engine
# ============================================================

class PatternClusterer:
    """
    Discover elevated-risk decision contexts.

    Clustering is based on position features only.
    Move-quality labels do not influence cluster
    membership; they are evaluated afterward.

    This reduces direct outcome leakage into the
    unsupervised clustering stage.
    """

    def __init__(
        self,
        config: PatternClusteringConfig | None = None,
    ) -> None:
        self.config = (
            config or PatternClusteringConfig()
        )

    def analyze(
        self,
        games: list[GamePatternInput]
        | tuple[GamePatternInput, ...],
    ) -> DecisionFingerprint:
        """Build a player's exploratory weakness report."""

        observations = extract_observations(
            games,
            max_observations=(
                self.config.max_observations
            ),
        )

        total = len(observations)

        failures = sum(
            item.is_failure
            for item in observations
        )

        baseline = (
            failures / total if total else 0.0
        )

        def empty_result(
            message: str,
        ) -> DecisionFingerprint:
            return DecisionFingerprint(
                status="insufficient_data",
                analyzed_games=len(games),
                evaluated_opportunities=total,
                mistake_count=failures,
                baseline_mistake_rate=baseline,
                clusters_evaluated=0,
                patterns=(),
                message=message,
            )

        if total < self.config.min_positions:
            return empty_result(
                "Not enough evaluated player decisions."
            )

        distinct_games = {
            item.game_sha256
            for item in observations
        }

        if (
            len(distinct_games)
            < self.config.min_distinct_games
        ):
            return empty_result(
                "More independent games are required."
            )

        vectors = np.asarray(
            [item.vector for item in observations],
            dtype=np.float64,
        )

        unique_vectors = len({
            item.vector
            for item in observations
        })

        cluster_count = min(
            self.config.n_clusters,
            unique_vectors,
        )

        if cluster_count == 1:
            labels = np.zeros(
                total,
                dtype=np.int64,
            )
        else:
            model = KMeans(
                n_clusters=cluster_count,
                random_state=self.config.random_state,
                n_init=10,
            )

            labels = model.fit_predict(vectors)

        candidates: list[WeaknessPattern] = []

        for cluster_id in sorted(set(labels.tolist())):
            members = [
                item
                for item, label in zip(
                    observations,
                    labels,
                )
                if label == cluster_id
            ]

            n = len(members)

            n_failures = sum(
                item.is_failure
                for item in members
            )

            n_games = len({
                item.game_sha256
                for item in members
            })

            if (
                n < self.config.min_positions
                or n_games < self.config.min_distinct_games
                or n_failures < self.config.min_mistakes
            ):
                continue

            observed_rate = n_failures / n

            prior = self.config.prior_strength

            adjusted_rate = (
                n_failures + prior * baseline
            ) / (n + prior)

            risk_lift = adjusted_rate - baseline

            lower_bound = wilson_lower_bound(
                n_failures,
                n,
            )

            # Require elevated risk on both the
            # smoothed estimate and the descriptive
            # Wilson lower bound.
            if (
                risk_lift < self.config.min_risk_lift
                or lower_bound <= baseline
            ):
                continue

            # Every input game has a single target
            # player color. Clusters may mix games
            # where that player was White or Black.
            # Label the context from the actual
            # player-relative feature values.
            own_exposure = [
                (
                    item.features.white
                    if item.features.side_to_move == "white"
                    else item.features.black
                )
                for item in members
            ]

            # describe_context operates on one color.
            # Use a normalized player-relative view
            # when games contain both colors.
            normalized_members = [
                normalize_observation_to_white(item)
                for item in members
            ]

            label, recommendation = describe_context(
                normalized_members,
                "white",
            )

            errors = sorted(
                (
                    item
                    for item in members
                    if item.is_failure
                ),
                key=lambda item: (
                    item.classification != "blunder",
                    -(
                        item.centipawn_loss
                        if item.centipawn_loss is not None
                        else -1
                    ),
                    item.game_sha256,
                    item.ply,
                ),
            )

            evidence = tuple(
                PatternEvidence(
                    game_sha256_prefix=(
                        item.game_sha256[:12]
                    ),
                    ply=item.ply,
                    move_san=item.move_san,
                    classification=item.classification,
                    centipawn_loss=item.centipawn_loss,
                )
                for item in errors[:3]
            )

            candidates.append(
                WeaknessPattern(
                    pattern_id="",
                    label=label,
                    opportunities=n,
                    mistakes=n_failures,
                    distinct_games=n_games,
                    mistake_rate=round(
                        observed_rate, 4
                    ),
                    adjusted_mistake_rate=round(
                        adjusted_rate, 4
                    ),
                    baseline_mistake_rate=round(
                        baseline, 4
                    ),
                    risk_lift=round(
                        risk_lift, 4
                    ),
                    wilson_lower_bound=round(
                        lower_bound, 4
                    ),
                    recommendation=recommendation,
                    evidence=evidence,
                )
            )

        candidates.sort(
            key=lambda item: (
                -item.risk_lift,
                -item.opportunities,
                item.label,
            )
        )

        patterns = tuple(
            PatternResultWithId(pattern, index)
            for index, pattern in enumerate(
                candidates,
                start=1,
            )
        )

        return DecisionFingerprint(
            status=(
                "patterns_detected"
                if patterns
                else "no_elevated_risk"
            ),
            analyzed_games=len(games),
            evaluated_opportunities=total,
            mistake_count=failures,
            baseline_mistake_rate=round(
                baseline, 4
            ),
            clusters_evaluated=len(
                set(labels.tolist())
            ),
            patterns=patterns,
            message=(
                "Recurring elevated-risk contexts found."
                if patterns
                else (
                    "No recurring elevated-risk context "
                    "met the current evidence thresholds."
                )
            ),
        )


# ============================================================
# Mixed-Color Normalization Helpers
# ============================================================

def normalize_observation_to_white(
    observation: DecisionObservation,
) -> DecisionObservation:
    """
    Create a presentation-only normalized observation.

    When the target player was Black, swap the side
    feature bundles so 'white' refers to the target
    player's features in cluster descriptions.

    The original position remains unchanged.
    """

    from dataclasses import replace

    position = observation.features

    if position.side_to_move == "white":
        return observation

    normalized = replace(
        position,
        side_to_move="white",
        white=position.black,
        black=position.white,
        material_balance_cp=(
            -position.material_balance_cp
        ),
    )

    return replace(
        observation,
        features=normalized,
    )


def PatternResultWithId(
    pattern: WeaknessPattern,
    number: int,
) -> WeaknessPattern:
    """Assign a stable display ID after risk sorting."""

    from dataclasses import replace

    return replace(
        pattern,
        pattern_id=f"P{number:02d}",
    )
