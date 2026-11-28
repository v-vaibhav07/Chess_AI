
"""
ChessDNA AI — Alembic Migration Environment
===========================================

Supports:
- SQLAlchemy 2.0 asynchronous PostgreSQL
- Supabase database connections
- Credentials loaded from Pydantic Settings
- Offline SQL generation
- Online asynchronous migrations
- Application-owned schema filtering
- External Supabase table protection
- Predictable migration version tracking

Security principles:
- Never hardcode database credentials
- Never print database connection strings
- Never automatically manage auth.users
- Never autogenerate deletion of unrelated tables
- Review every migration before applying it

Run Alembic from the backend directory.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import get_settings
from app.db.base import Base

# Import all currently implemented ORM models.
# Registration populates Base.metadata.
#
# Future models must also be imported into this
# migration environment.

from app.db.models.user import UserProfile  # noqa: F401
from app.db.models.game import ChessGame  # noqa: F401


# ============================================================
# Alembic Configuration
# ============================================================

config = context.config

logger = logging.getLogger("chessdna.migrations")

target_metadata = Base.metadata

VERSION_TABLE = "chessdna_alembic_version"

MANAGED_SCHEMA = "public"


# ============================================================
# Managed Tables
# ============================================================

# Only application-owned, public-schema tables
# may be managed by Alembic.
#
# The external auth.users reference is marked with:
#
# info={"external_table": True}
#
# and is excluded from migration generation.

MANAGED_TABLE_NAMES = frozenset(
    table.name
    for table in target_metadata.tables.values()
    if table.schema in (None, MANAGED_SCHEMA)
    and not table.info.get("external_table", False)
)

if not MANAGED_TABLE_NAMES:
    raise RuntimeError(
        "No application database models were registered. "
        "Check the ORM model imports in alembic/env.py."
    )


# ============================================================
# Schema and Table Filters
# ============================================================

def include_name(
    name: str | None,
    type_: str,
    parent_names: dict[str, Any],
) -> bool:
    """
    Restrict reflected database objects.

    This protects unrelated Supabase tables against
    accidental drop operations during autogeneration.

    We inspect only the default schema, which must
    resolve to public for our application connection.
    """

    if type_ == "schema":
        return name in (None, MANAGED_SCHEMA)

    if type_ == "table":
        schema = parent_names.get("schema_name")

        return (
            schema in (None, MANAGED_SCHEMA)
            and name in MANAGED_TABLE_NAMES
        )

    return True


def include_object(
    obj: Any,
    name: str,
    type_: str,
    reflected: bool,
    compare_to: Any,
) -> bool:
    """
    Exclude external ORM metadata objects.

    In particular, never generate CREATE TABLE
    or DROP TABLE instructions for auth.users.
    """

    if type_ == "table":
        if obj.info.get("external_table", False):
            return False

        if obj.schema not in (None, MANAGED_SCHEMA):
            return False

        if name not in MANAGED_TABLE_NAMES:
            return False

    return True


# ============================================================
# Shared Migration Configuration
# ============================================================

def migration_options() -> dict[str, Any]:
    """
    Return shared Alembic configuration options.

    Restrict schema comparison to ChessDNA tables.
    """

    return {
        "target_metadata": target_metadata,
        "include_name": include_name,
        "include_object": include_object,
        "include_schemas": False,
        "compare_type": True,
        "compare_server_default": False,
        "version_table": VERSION_TABLE,
        "version_table_schema": MANAGED_SCHEMA,
    }


# ============================================================
# Online Migration Runner
# ============================================================

def run_migrations_with_connection(
    connection: Any,
) -> None:
    """
    Execute Alembic migrations using a synchronous
    wrapper around the async database connection.
    """

    context.configure(
        connection=connection,
        **migration_options(),
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """
    Run migrations through SQLAlchemy's async engine.

    Uses NullPool to avoid maintaining a persistent
    application connection pool during migrations.

    For Supabase connections, require TLS.
    """

    settings = get_settings()

    if settings.database_url is None:
        raise RuntimeError(
            "CHESSDNA_DATABASE_URL is missing. "
            "Configure it in backend/.env."
        )

    raw_url = (
        settings.database_url.get_secret_value()
    )

    database_url = make_url(raw_url)

    if database_url.drivername != "postgresql+asyncpg":
        raise RuntimeError(
            "Alembic requires the "
            "postgresql+asyncpg database driver."
        )

    host = (database_url.host or "").lower()

    is_supabase_pooler = host.endswith(
        ".pooler.supabase.com"
    )

    is_supabase_direct = (
        host.startswith("db.")
        and host.endswith(".supabase.co")
    )

    is_supabase = (
        is_supabase_pooler
        or is_supabase_direct
    )

    # Match the application's session-pooler policy.
    if is_supabase_pooler and database_url.port == 6543:
        raise RuntimeError(
            "Use the Supabase session pooler "
            "on port 5432, not transaction mode."
        )

    connect_args: dict[str, Any] = {
        "timeout": 10,
        "command_timeout": (
            settings.request_timeout_seconds
        ),
    }

    if is_supabase:
        connect_args["ssl"] = "require"

    engine = create_async_engine(
        database_url,
        poolclass=pool.NullPool,
        pool_pre_ping=True,
        connect_args=connect_args,
        echo=False,
    )

    try:
        async with engine.connect() as connection:
            # Alembic uses synchronous migration internals.
            # run_sync bridges them to SQLAlchemy asyncio.
            await connection.run_sync(
                run_migrations_with_connection
            )

    finally:
        await engine.dispose()


def run_migrations_online() -> None:
    """
    CLI entry point for online migrations.

    Called by Alembic when --sql is not supplied.
    """

    asyncio.run(run_async_migrations())


# ============================================================
# Offline SQL Generation
# ============================================================

def run_migrations_offline() -> None:
    """
    Generate PostgreSQL migration SQL without opening
    an actual database connection.

    Offline mode does not need database credentials.
    """

    context.configure(
        dialect_name="postgresql",
        literal_binds=True,
        dialect_opts={
            "paramstyle": "named",
        },
        **migration_options(),
    )

    with context.begin_transaction():
        context.run_migrations()


# ============================================================
# Entry Point
# ============================================================

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
