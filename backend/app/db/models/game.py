
"""
ChessDNA AI — Chess Game Model
=============================

Stores completed chess games imported by users.

Features:
- UUID-based game identity
- Profile ownership
- Raw PGN storage
- SHA-256 duplicate detection
- Game metadata
- Analysis lifecycle tracking
- PostgreSQL indexes and constraints
- Cascading deletion with the owning profile

Game content must be validated by python-chess
before insertion.

This model does not perform external API requests.
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    Date,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import (
    JSONB,
    UUID as PG_UUID,
)
from sqlalchemy.ext.mutable import MutableDict
from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship,
)

from app.db.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)

if TYPE_CHECKING:
    from app.db.models.user import UserProfile


# ============================================================
# Chess Game Model
# ============================================================

class ChessGame(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    """
    A completed chess game belonging to one user.

    The backend must verify authenticated ownership
    before any read, update, or deletion.

    PGN records may contain usernames or comments,
    so they must not be publicly exposed.
    """

    __tablename__ = "chess_games"

    # --------------------------------------------------------
    # Database Constraints and Indexes
    # --------------------------------------------------------

    __table_args__ = (
        UniqueConstraint(
            "owner_id",
            "pgn_sha256",
            name="uq_chess_games_owner_pgn_sha256",
        ),

        CheckConstraint(
            "result IN "
            "('1-0', '0-1', '1/2-1/2', '*')",
            name="valid_result",
        ),

        CheckConstraint(
            "source IN ('pgn_upload', 'demo')",
            name="valid_source",
        ),

        CheckConstraint(
            "analysis_status IN "
            "('pending', 'processing', "
            "'completed', 'failed')",
            name="valid_analysis_status",
        ),

        CheckConstraint(
            "pgn_sha256 ~ '^[0-9a-f]{64}$'",
            name="valid_pgn_sha256",
        ),

        Index(
            "ix_chess_games_owner_played_on",
            "owner_id",
            "played_on",
        ),

        Index(
            "ix_chess_games_owner_analysis",
            "owner_id",
            "analysis_status",
        ),
    )

    # --------------------------------------------------------
    # Ownership
    # --------------------------------------------------------

    owner_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey(
            "profiles.id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    owner: Mapped["UserProfile"] = relationship(
        "UserProfile",
        back_populates="games",
        lazy="raise",
    )

    # --------------------------------------------------------
    # Game Source
    # --------------------------------------------------------

    # pgn_upload: Imported PGN supplied by the user
    # demo:       Approved sample/test game

    source: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="pgn_upload",
        server_default="pgn_upload",
    )

    # --------------------------------------------------------
    # Chess Game Content
    # --------------------------------------------------------

    pgn_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # SHA-256 of the original uploaded PGN content.
    #
    # This prevents exact-content duplicate imports.
    # Canonical game deduplication will be implemented
    # separately in the PGN ingestion service.

    pgn_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    # --------------------------------------------------------
    # Player Information
    # --------------------------------------------------------

    white_player: Mapped[
        str | None
    ] = mapped_column(
        String(100),
        nullable=True,
    )

    black_player: Mapped[
        str | None
    ] = mapped_column(
        String(100),
        nullable=True,
    )

    # --------------------------------------------------------
    # Game Metadata
    # --------------------------------------------------------

    result: Mapped[str] = mapped_column(
        String(7),
        nullable=False,
        default="*",
        server_default="*",
    )

    played_on: Mapped[
        date | None
    ] = mapped_column(
        Date,
        nullable=True,
    )

    opening_eco: Mapped[
        str | None
    ] = mapped_column(
        String(6),
        nullable=True,
    )

    time_control: Mapped[
        str | None
    ] = mapped_column(
        String(32),
        nullable=True,
    )

    # Other validated PGN headers.
    #
    # Avoid mutating nested JSON objects in place;
    # assign updated dictionaries when necessary.

    pgn_headers: Mapped[
        dict[str, Any]
    ] = mapped_column(
        MutableDict.as_mutable(JSONB),
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    # --------------------------------------------------------
    # Analysis Lifecycle
    # --------------------------------------------------------

    # pending:
    #   Waiting for chess-engine analysis.
    #
    # processing:
    #   Background worker is analyzing the game.
    #
    # completed:
    #   Analysis results have been persisted.
    #
    # failed:
    #   Analysis could not be completed.

    analysis_status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="pending",
        server_default="pending",
    )

    # --------------------------------------------------------
    # Debug Representation
    # --------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"ChessGame("
            f"id={self.id!s}, "
            f"owner_id={self.owner_id!s}, "
            f"analysis_status={self.analysis_status!r}"
            f")"
        )
