
"""
ChessDNA AI — User Profile Model
================================

Persistent profile data associated with Supabase Auth.

Design:
- Supabase Auth manages authentication.
- public.profiles stores chess-related user data.
- Profile ID matches auth.users.id.
- Private preferences use PostgreSQL JSONB.
- Associated chess games support database-level cascading.
- No passwords or access tokens are stored here.

IMPORTANT:
The auth.users metadata stub below represents an
EXTERNAL Supabase-managed table.

Alembic must exclude external metadata tables from
table creation and autogeneration. Never create the
entire metadata with Base.metadata.create_all().
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    Column,
    ForeignKey,
    String,
    Table,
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

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.db.models.game import ChessGame


# ============================================================
# External Supabase Auth Table Reference
# ============================================================

# This is only a metadata reference.
# Supabase already owns and manages auth.users.
#
# Our Alembic configuration will explicitly skip
# tables marked as external_table.

AUTH_USERS = Table(
    "users",
    Base.metadata,
    Column(
        "id",
        PG_UUID(as_uuid=True),
        primary_key=True,
    ),
    schema="auth",
    info={
        "external_table": True,
    },
)


# ============================================================
# User Profile
# ============================================================

class UserProfile(TimestampMixin, Base):
    """
    Public-schema profile linked to Supabase Auth.

    The id must come from a verified authenticated
    user's JWT subject, never from arbitrary input.

    Chess.com usernames are user-provided identifiers,
    not proof of Chess.com account ownership.
    """

    __tablename__ = "profiles"

    # --------------------------------------------------------
    # Primary Key / Supabase Auth Identity
    # --------------------------------------------------------

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey(
            AUTH_USERS.c.id,
            ondelete="CASCADE",
        ),
        primary_key=True,
        nullable=False,
    )

    # --------------------------------------------------------
    # Basic Profile Information
    # --------------------------------------------------------

    display_name: Mapped[str | None] = mapped_column(
        String(80),
        nullable=True,
    )

    chesscom_username: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        index=True,
    )

    # --------------------------------------------------------
    # Personalization Data
    # --------------------------------------------------------

    # Examples of future preferences:
    # - Preferred time control
    # - Favorite chess openings
    # - Training difficulty
    # - Daily learning goals
    #
    # These are preferences supplied by the user.
    # Inferred playing weaknesses will be stored
    # separately with appropriate evidence.

    training_preferences: Mapped[
        dict[str, Any]
    ] = mapped_column(
        MutableDict.as_mutable(JSONB),
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    # --------------------------------------------------------
    # Relationships
    # --------------------------------------------------------

    games: Mapped[list["ChessGame"]] = relationship(
        "ChessGame",
        back_populates="owner",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )

    # --------------------------------------------------------
    # Debug Representation
    # --------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"UserProfile(id={self.id!s})"
        )
