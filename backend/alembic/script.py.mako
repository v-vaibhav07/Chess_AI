
"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision}
Create Date: ${create_date}

ChessDNA AI database migration.
Review generated operations before applying them.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

${imports if imports else ""}


# Alembic revision identifiers.
revision: str = ${repr(up_revision)}
down_revision: Union[str, Sequence[str], None] = ${repr(down_revision)}
branch_labels: Union[str, Sequence[str], None] = ${repr(branch_labels)}
depends_on: Union[str, Sequence[str], None] = ${repr(depends_on)}


def upgrade() -> None:
    """Apply this database migration."""
    ${upgrades if upgrades else "pass"}


def downgrade() -> None:
    """Reverse this database migration."""
    ${downgrades if downgrades else "pass"}
