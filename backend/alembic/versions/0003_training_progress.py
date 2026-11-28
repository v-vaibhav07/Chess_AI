"""Add owner-scoped, revisioned training progress snapshots.

Revision ID: 0003_training_progress
Revises: 0002_analysis_storage

Only the authenticated owner's profile may be read through RLS.
All writes go through authenticated FastAPI endpoints using the server's
PostgreSQL connection and explicit owner filtering. No direct client writes.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "0003_training_progress"
down_revision: Union[str, None] = "0002_analysis_storage"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "training_progress",
        sa.Column("user_id", UUID(as_uuid=True), nullable=False),
        sa.Column("progress", JSONB(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.text("now()")),
        sa.PrimaryKeyConstraint("user_id", name="pk_training_progress"),
        sa.ForeignKeyConstraint(["user_id"], ["profiles.id"],
                                name="fk_training_progress_profile", ondelete="CASCADE"),
        sa.CheckConstraint("revision >= 1", name="ck_training_progress_revision"),
        sa.CheckConstraint(
            "jsonb_typeof(progress) = 'object' "
            "AND progress ->> 'version' = '1' "
            "AND progress ->> 'userId' = user_id::text "
            "AND jsonb_typeof(progress -> 'exercises') = 'object' "
            "AND jsonb_typeof(progress -> 'history') = 'array'",
            name="ck_training_progress_format",
        ),
        sa.CheckConstraint(
            "pg_column_size(progress) <= 131072",
            name="ck_training_progress_size",
        ),
    )
    op.execute("ALTER TABLE public.training_progress ENABLE ROW LEVEL SECURITY")
    # Restrict direct PostgREST access to owner reads; FastAPI validates writes.
    op.execute("REVOKE INSERT, UPDATE, DELETE ON TABLE public.training_progress FROM PUBLIC, anon, authenticated")
    op.execute("GRANT SELECT ON TABLE public.training_progress TO authenticated")
    op.execute(
        "CREATE POLICY training_progress_owner_select ON public.training_progress "
        "FOR SELECT TO authenticated USING (user_id = (SELECT auth.uid()))"
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS training_progress_owner_select ON public.training_progress")
    op.drop_table("training_progress")
