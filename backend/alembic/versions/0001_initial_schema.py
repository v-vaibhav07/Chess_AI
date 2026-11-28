
"""
ChessDNA AI — Initial Database Schema
=====================================

Revision: 0001_initial_schema

Creates:
    public.profiles
    public.chess_games

Includes:
    - UUID primary keys
    - Supabase Auth foreign key
    - Ownership relationships
    - Database constraints
    - Performance indexes
    - Row Level Security
    - Owner-only read policies
    - Explicit database privileges

Security design:
    - Anonymous users cannot access these tables.
    - Authenticated users can read only their own data.
    - Client-side writes are disabled.
    - Authenticated writes must go through FastAPI.
    - FastAPI must independently validate user ownership.

Supabase-managed tables are never modified.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# ============================================================
# Alembic Revision Identifiers
# ============================================================

revision: str = "0001_initial_schema"

down_revision: Union[
    str,
    Sequence[str],
    None,
] = None

branch_labels: Union[
    str,
    Sequence[str],
    None,
] = None

depends_on: Union[
    str,
    Sequence[str],
    None,
] = None


# ============================================================
# Upgrade
# ============================================================

def upgrade() -> None:
    """
    Create the initial ChessDNA AI database schema.

    This migration assumes:
        - Supabase PostgreSQL exists.
        - The public schema exists.
        - Supabase Auth is available.
        - auth.users already exists.
        - The connection has migration privileges.
    """

    # --------------------------------------------------------
    # 1. User profiles
    # --------------------------------------------------------

    op.create_table(
        "profiles",

        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "display_name",
            sa.String(length=80),
            nullable=True,
        ),

        sa.Column(
            "chesscom_username",
            sa.String(length=100),
            nullable=True,
        ),

        sa.Column(
            "training_preferences",
            postgresql.JSONB(),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),

        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),

        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),

        sa.PrimaryKeyConstraint(
            "id",
            name="pk_profiles",
        ),

        schema="public",
    )

    # Link profiles to existing Supabase Auth users.
    # We reference auth.users but never create or
    # modify the Supabase-managed table.

    op.create_foreign_key(
        "fk_profiles_id_users",
        source_table="profiles",
        referent_table="users",
        local_cols=["id"],
        remote_cols=["id"],
        source_schema="public",
        referent_schema="auth",
        ondelete="CASCADE",
    )

    op.create_index(
        "ix_profiles_chesscom_username",
        "profiles",
        ["chesscom_username"],
        unique=False,
        schema="public",
    )

    # --------------------------------------------------------
    # 2. Chess games
    # --------------------------------------------------------

    op.create_table(
        "chess_games",

        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "owner_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "source",
            sa.String(length=16),
            server_default=sa.text("'pgn_upload'"),
            nullable=False,
        ),

        sa.Column(
            "pgn_text",
            sa.Text(),
            nullable=False,
        ),

        sa.Column(
            "pgn_sha256",
            sa.String(length=64),
            nullable=False,
        ),

        sa.Column(
            "white_player",
            sa.String(length=100),
            nullable=True,
        ),

        sa.Column(
            "black_player",
            sa.String(length=100),
            nullable=True,
        ),

        sa.Column(
            "result",
            sa.String(length=7),
            server_default=sa.text("'*'"),
            nullable=False,
        ),

        sa.Column(
            "played_on",
            sa.Date(),
            nullable=True,
        ),

        sa.Column(
            "opening_eco",
            sa.String(length=6),
            nullable=True,
        ),

        sa.Column(
            "time_control",
            sa.String(length=32),
            nullable=True,
        ),

        sa.Column(
            "pgn_headers",
            postgresql.JSONB(),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),

        sa.Column(
            "analysis_status",
            sa.String(length=16),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),

        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),

        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),

        sa.PrimaryKeyConstraint(
            "id",
            name="pk_chess_games",
        ),

        sa.UniqueConstraint(
            "owner_id",
            "pgn_sha256",
            name="uq_chess_games_owner_pgn_sha256",
        ),

        sa.CheckConstraint(
            "source IN ('pgn_upload', 'demo')",
            name="ck_chess_games_valid_source",
        ),

        sa.CheckConstraint(
            "result IN "
            "('1-0', '0-1', '1/2-1/2', '*')",
            name="ck_chess_games_valid_result",
        ),

        sa.CheckConstraint(
            "analysis_status IN "
            "('pending', 'processing', "
            "'completed', 'failed')",
            name="ck_chess_games_valid_analysis_status",
        ),

        sa.CheckConstraint(
            "pgn_sha256 ~ '^[0-9a-f]{64}$'",
            name="ck_chess_games_valid_pgn_sha256",
        ),

        schema="public",
    )

    # --------------------------------------------------------
    # 3. Game ownership foreign key
    # --------------------------------------------------------

    op.create_foreign_key(
        "fk_chess_games_owner_id_profiles",
        source_table="chess_games",
        referent_table="profiles",
        local_cols=["owner_id"],
        remote_cols=["id"],
        source_schema="public",
        referent_schema="public",
        ondelete="CASCADE",
    )

    # --------------------------------------------------------
    # 4. Performance indexes
    # --------------------------------------------------------

    op.create_index(
        "ix_chess_games_owner_played_on",
        "chess_games",
        ["owner_id", "played_on"],
        unique=False,
        schema="public",
    )

    op.create_index(
        "ix_chess_games_owner_analysis",
        "chess_games",
        ["owner_id", "analysis_status"],
        unique=False,
        schema="public",
    )

    # --------------------------------------------------------
    # 5. Enable Row Level Security
    # --------------------------------------------------------

    op.execute(
        "ALTER TABLE public.profiles "
        "ENABLE ROW LEVEL SECURITY"
    )

    op.execute(
        "ALTER TABLE public.chess_games "
        "ENABLE ROW LEVEL SECURITY"
    )

    # --------------------------------------------------------
    # 6. Restrict default table privileges
    # --------------------------------------------------------

    # Prevent accidental access through the
    # anonymous database API role.
    #
    # Authenticated users receive read-only access.
    # All writes go through the FastAPI backend,
    # which must enforce authorization itself.

    op.execute(
        "REVOKE ALL PRIVILEGES ON TABLE "
        "public.profiles, public.chess_games "
        "FROM PUBLIC, anon, authenticated"
    )

    op.execute(
        "GRANT SELECT ON TABLE "
        "public.profiles, public.chess_games "
        "TO authenticated"
    )

    # --------------------------------------------------------
    # 7. Profile ownership policy
    # --------------------------------------------------------

    # auth.uid() is supplied by Supabase Auth.
    # Only the authenticated user's own profile
    # can be read through the Data API.

    op.execute(
        """
        CREATE POLICY profiles_select_own
        ON public.profiles
        FOR SELECT
        TO authenticated
        USING (
            id = (SELECT auth.uid())
        )
        """
    )

    # --------------------------------------------------------
    # 8. Chess game ownership policy
    # --------------------------------------------------------

    op.execute(
        """
        CREATE POLICY chess_games_select_own
        ON public.chess_games
        FOR SELECT
        TO authenticated
        USING (
            owner_id = (SELECT auth.uid())
        )
        """
    )

    # No INSERT, UPDATE, or DELETE policies are
    # created for client-side database access.
    #
    # Future FastAPI services will handle writes
    # after JWT authentication and ownership checks.


# ============================================================
# Downgrade
# ============================================================

def downgrade() -> None:
    """
    Remove the initial ChessDNA AI tables.

    WARNING:
        Downgrading this revision permanently deletes
        application profile and game data.

    Never run a downgrade on production without an
    appropriate backup and recovery plan.
    """

    # Policies are tied to their tables.
    # Drop them explicitly for clarity.

    op.execute(
        "DROP POLICY IF EXISTS "
        "chess_games_select_own "
        "ON public.chess_games"
    )

    op.execute(
        "DROP POLICY IF EXISTS "
        "profiles_select_own "
        "ON public.profiles"
    )

    # Indexes and foreign keys owned by these tables
    # are removed automatically by PostgreSQL.

    op.drop_table(
        "chess_games",
        schema="public",
    )

    op.drop_table(
        "profiles",
        schema="public",
    )

    # auth.users and all Supabase-managed objects
    # remain untouched.
