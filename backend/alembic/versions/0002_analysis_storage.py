
"""
ChessDNA AI — Analysis Storage Migration
========================================

Revision ID: 0002_analysis_storage
Revises:     0001_initial_schema

Creates:
- game_analyses
- decision_fingerprints

Adds:
- Composite ownership reference for chess_games
- Indexes and integrity constraints
- Row Level Security policies
- Read-only authenticated client permissions

Security:
    Anonymous clients get no table access.

    Authenticated Supabase clients may SELECT
    their own records only.

    No direct INSERT, UPDATE or DELETE permissions
    are granted to authenticated clients.

    The trusted backend performs writes after
    validating the user's JWT and resource ownership.

This migration is additive.

Downgrading intentionally removes the analysis
tables and their stored results.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op
from sqlalchemy.dialects import postgresql


# ============================================================
# Revision Identifiers
# ============================================================

revision: str = "0002_analysis_storage"

down_revision: Union[str, None] = (
    "0001_initial_schema"
)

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
    Add persistent analysis storage.

    The existing chess_games.id remains the primary
    key. A composite unique constraint is additionally
    needed so PostgreSQL can enforce game ownership
    through a composite foreign key.
    """

    # --------------------------------------------------------
    # 1. Strengthen chess game ownership references
    # --------------------------------------------------------

    op.create_unique_constraint(
        "uq_chess_games_id_owner_id",
        "chess_games",
        ["id", "owner_id"],
    )

    # --------------------------------------------------------
    # 2. Individual Game Analysis
    # --------------------------------------------------------

    op.create_table(
        "game_analyses",

        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            nullable=False,
            server_default=sa.text(
                "gen_random_uuid()"
            ),
        ),

        sa.Column(
            "owner_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "game_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "schema_version",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text(
                "'chessdna.analysis.v1'"
            ),
        ),

        sa.Column(
            "player_color",
            sa.String(length=5),
            nullable=True,
        ),

        sa.Column(
            "status",
            sa.String(length=20),
            nullable=False,
            server_default=sa.text("'pending'"),
        ),

        sa.Column(
            "engine_name",
            sa.String(length=100),
            nullable=True,
        ),

        sa.Column(
            "engine_depth",
            sa.Integer(),
            nullable=True,
        ),

        sa.Column(
            "moves_analyzed",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),

        sa.Column(
            "positions_evaluated",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),

        sa.Column(
            "analysis_payload",
            postgresql.JSONB(),
            nullable=True,
        ),

        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),

        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),

        sa.ForeignKeyConstraint(
            ["owner_id"],
            ["profiles.id"],
            name="fk_game_analyses_owner",
            ondelete="CASCADE",
        ),

        sa.ForeignKeyConstraint(
            ["game_id", "owner_id"],
            [
                "chess_games.id",
                "chess_games.owner_id",
            ],
            name="fk_game_analyses_owned_game",
            ondelete="CASCADE",
        ),

        sa.UniqueConstraint(
            "owner_id",
            "game_id",
            "schema_version",
            name=(
                "uq_game_analyses_owner_game_version"
            ),
        ),

        sa.CheckConstraint(
            "status IN ("
            "'pending', 'processing', "
            "'completed', 'failed')",
            name="ck_game_analyses_status",
        ),

        sa.CheckConstraint(
            "player_color IS NULL OR "
            "player_color IN ('white', 'black')",
            name="ck_game_analyses_player_color",
        ),

        sa.CheckConstraint(
            "engine_depth IS NULL OR engine_depth > 0",
            name="ck_game_analyses_engine_depth",
        ),

        sa.CheckConstraint(
            "moves_analyzed >= 0 AND "
            "positions_evaluated >= 0",
            name="ck_game_analyses_counts",
        ),
    )

    op.create_index(
        "ix_game_analyses_owner_created_at",
        "game_analyses",
        ["owner_id", "created_at"],
    )

    # --------------------------------------------------------
    # 3. Player Decision Fingerprints
    # --------------------------------------------------------

    op.create_table(
        "decision_fingerprints",

        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            nullable=False,
            server_default=sa.text(
                "gen_random_uuid()"
            ),
        ),

        sa.Column(
            "owner_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "player_name",
            sa.String(length=100),
            nullable=False,
        ),

        sa.Column(
            "schema_version",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text(
                "'chessdna.analysis.v1'"
            ),
        ),

        sa.Column(
            "analyzed_games",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),

        sa.Column(
            "evaluated_opportunities",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),

        sa.Column(
            "mistake_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),

        sa.Column(
            "fingerprint_payload",
            postgresql.JSONB(),
            nullable=False,
        ),

        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),

        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),

        sa.ForeignKeyConstraint(
            ["owner_id"],
            ["profiles.id"],
            name="fk_decision_fingerprints_owner",
            ondelete="CASCADE",
        ),

        sa.UniqueConstraint(
            "owner_id",
            "player_name",
            "schema_version",
            name=(
                "uq_decision_fingerprints_"
                "owner_player_version"
            ),
        ),

        sa.CheckConstraint(
            "analyzed_games >= 0 AND "
            "evaluated_opportunities >= 0 AND "
            "mistake_count >= 0 AND "
            "mistake_count <= evaluated_opportunities",
            name="ck_decision_fingerprints_counts",
        ),

        sa.CheckConstraint(
            "length(trim(player_name)) > 0",
            name="ck_decision_fingerprints_player_name",
        ),
    )

    op.create_index(
        "ix_decision_fingerprints_owner_updated_at",
        "decision_fingerprints",
        ["owner_id", "updated_at"],
    )

    # --------------------------------------------------------
    # 4. Row Level Security
    # --------------------------------------------------------

    op.execute(
        "ALTER TABLE public.game_analyses "
        "ENABLE ROW LEVEL SECURITY"
    )

    op.execute(
        "ALTER TABLE public.decision_fingerprints "
        "ENABLE ROW LEVEL SECURITY"
    )

    # Clear any default public/API role permissions.
    op.execute(
        "REVOKE ALL ON TABLE "
        "public.game_analyses "
        "FROM PUBLIC, anon, authenticated"
    )

    op.execute(
        "REVOKE ALL ON TABLE "
        "public.decision_fingerprints "
        "FROM PUBLIC, anon, authenticated"
    )

    # Authenticated clients receive SELECT only.
    op.execute(
        "GRANT SELECT ON TABLE "
        "public.game_analyses "
        "TO authenticated"
    )

    op.execute(
        "GRANT SELECT ON TABLE "
        "public.decision_fingerprints "
        "TO authenticated"
    )

    # --------------------------------------------------------
    # 5. Owner-Scoped SELECT Policies
    # --------------------------------------------------------

    op.execute(
        """
        CREATE POLICY game_analyses_owner_select
        ON public.game_analyses
        FOR SELECT
        TO authenticated
        USING (
            (SELECT auth.uid()) = owner_id
        )
        """
    )

    op.execute(
        """
        CREATE POLICY decision_fingerprints_owner_select
        ON public.decision_fingerprints
        FOR SELECT
        TO authenticated
        USING (
            (SELECT auth.uid()) = owner_id
        )
        """
    )


# ============================================================
# Downgrade
# ============================================================

def downgrade() -> None:
    """
    Remove Step 19 analysis storage.

    WARNING:
        Downgrading deletes saved analysis results
        and Decision Fingerprint snapshots.

        Existing player profiles and chess games
        remain intact.
    """

    op.drop_index(
        "ix_decision_fingerprints_owner_updated_at",
        table_name="decision_fingerprints",
    )

    op.drop_table(
        "decision_fingerprints"
    )

    op.drop_index(
        "ix_game_analyses_owner_created_at",
        table_name="game_analyses",
    )

    op.drop_table(
        "game_analyses"
    )

    op.drop_constraint(
        "uq_chess_games_id_owner_id",
        "chess_games",
        type_="unique",
    )
