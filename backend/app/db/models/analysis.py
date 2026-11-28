
"""
ChessDNA AI — Persistent Analysis Models
========================================

PostgreSQL tables:

1. game_analyses
   Stores an individual game's move-by-move analysis.

2. decision_fingerprints
   Stores the latest versioned weakness-pattern
   snapshot for a player label and authenticated owner.

Security and integrity:
- Every record belongs to a Supabase user profile.
- Game analyses reference a game AND its owner.
- Database constraints prevent cross-owner links.
- The API must independently verify ownership.
- JSONB contains versioned analysis results.
- No authentication tokens or DB secrets are stored.

These models describe storage only.
They do not run Stockfish or write data themselves.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import (
    JSONB,
    UUID as PG_UUID,
)
from sqlalchemy.orm import (
    Mapped,
    mapped_column,
)

from app.db.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


ANALYSIS_SCHEMA_VERSION = "chessdna.analysis.v1"


# ============================================================
# Individual Game Analysis
# ============================================================

class GameAnalysis(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    """
    Versioned analysis for one imported chess game.

    One row is maintained per:
        owner_id + game_id + schema_version

    The composite game/owner foreign key prevents
    an analysis from referencing another user's game.

    analysis_payload stores move reports and position
    features, not the original PGN text.
    """

    __tablename__ = "game_analyses"

    owner_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey(
            "profiles.id",
            ondelete="CASCADE",
            name="fk_game_analyses_owner",
        ),
        nullable=False,
    )

    game_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        nullable=False,
    )

    schema_version: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default=ANALYSIS_SCHEMA_VERSION,
        server_default=text(
            "'chessdna.analysis.v1'"
        ),
    )

    player_color: Mapped[str | None] = mapped_column(
        String(5),
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
        server_default=text("'pending'"),
    )

    engine_name: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    engine_depth: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    moves_analyzed: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )

    positions_evaluated: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )

    analysis_payload: Mapped[
        dict[str, Any] | None
    ] = mapped_column(
        JSONB,
        nullable=True,
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["game_id", "owner_id"],
            [
                "chess_games.id",
                "chess_games.owner_id",
            ],
            name="fk_game_analyses_owned_game",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "owner_id",
            "game_id",
            "schema_version",
            name="uq_game_analyses_owner_game_version",
        ),
        CheckConstraint(
            "status IN ("
            "'pending', 'processing', "
            "'completed', 'failed')",
            name="ck_game_analyses_status",
        ),
        CheckConstraint(
            "player_color IS NULL OR "
            "player_color IN ('white', 'black')",
            name="ck_game_analyses_player_color",
        ),
        CheckConstraint(
            "engine_depth IS NULL OR engine_depth > 0",
            name="ck_game_analyses_engine_depth",
        ),
        CheckConstraint(
            "moves_analyzed >= 0 AND "
            "positions_evaluated >= 0",
            name="ck_game_analyses_counts",
        ),
        Index(
            "ix_game_analyses_owner_created_at",
            "owner_id",
            "created_at",
        ),
    )


# ============================================================
# Player Decision Fingerprint
# ============================================================

class DecisionFingerprintSnapshot(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    """
    Latest saved decision fingerprint for a player.

    A snapshot summarizes recurring weaknesses across
    multiple analyzed games.

    The player_name is a normalized PGN label and
    must not be treated as proof of account ownership.

    One snapshot exists per:
        owner_id + player_name + schema_version

    Later persistence services will replace the stored
    snapshot atomically when new games are analyzed.
    """

    __tablename__ = "decision_fingerprints"

    owner_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey(
            "profiles.id",
            name="fk_decision_fingerprints_owner",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    player_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    schema_version: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default=ANALYSIS_SCHEMA_VERSION,
        server_default=text(
            "'chessdna.analysis.v1'"
        ),
    )

    analyzed_games: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )

    evaluated_opportunities: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )

    mistake_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )

    fingerprint_payload: Mapped[
        dict[str, Any]
    ] = mapped_column(
        JSONB,
        nullable=False,
    )

    __table_args__ = (
        UniqueConstraint(
            "owner_id",
            "player_name",
            "schema_version",
            name=(
                "uq_decision_fingerprints_"
                "owner_player_version"
            ),
        ),
        CheckConstraint(
            "analyzed_games >= 0 AND "
            "evaluated_opportunities >= 0 AND "
            "mistake_count >= 0 AND "
            "mistake_count <= evaluated_opportunities",
            name="ck_decision_fingerprints_counts",
        ),
        CheckConstraint(
            "length(trim(player_name)) > 0",
            name="ck_decision_fingerprints_player_name",
        ),
        Index(
            "ix_decision_fingerprints_owner_updated_at",
            "owner_id",
            "updated_at",
        ),
    )
