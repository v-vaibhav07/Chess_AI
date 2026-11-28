
"""
ChessDNA AI — Async Database Session Management
================================================

Responsibilities:
- Create SQLAlchemy asynchronous database engine
- Manage database connection pool
- Provide isolated request-level sessions
- Roll back failed transactions
- Run connectivity checks
- Release connections during shutdown

The engine is initialized once per application instance.

Database credentials are never printed or logged.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import HTTPException, Request
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings


# ============================================================
# Custom Database Errors
# ============================================================

class DatabaseConfigurationError(RuntimeError):
    """Raised when database configuration is invalid."""


class DatabaseNotInitializedError(RuntimeError):
    """Raised when database services are unavailable."""


# ============================================================
# Async Database Manager
# ============================================================

class DatabaseManager:
    """
    Manage one asynchronous database engine.

    Lifecycle:
        1. Instantiate with validated Settings
        2. Call initialize() during application startup
        3. Use session() for database operations
        4. Call close() during application shutdown

    Creating the engine does not immediately open a
    network connection.

    A database connection is acquired when needed.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        self._engine: AsyncEngine | None = None

        self._session_factory: (
            async_sessionmaker[AsyncSession] | None
        ) = None

    # --------------------------------------------------------
    # Configuration State
    # --------------------------------------------------------

    @property
    def is_configured(self) -> bool:
        """Whether database credentials are configured."""

        return self.settings.database_configured

    @property
    def is_initialized(self) -> bool:
        """Whether the SQLAlchemy engine has been created."""

        return self._engine is not None

    @property
    def engine(self) -> AsyncEngine:
        """Return the initialized engine."""

        if self._engine is None:
            raise DatabaseNotInitializedError(
                "Database engine has not been initialized."
            )

        return self._engine

    @property
    def session_factory(
        self,
    ) -> async_sessionmaker[AsyncSession]:
        """Return the initialized session factory."""

        if self._session_factory is None:
            raise DatabaseNotInitializedError(
                "Database session factory is unavailable."
            )

        return self._session_factory

    # --------------------------------------------------------
    # Engine Initialization
    # --------------------------------------------------------

    def initialize(self) -> None:
        """
        Configure the PostgreSQL async engine.

        Safe to call more than once.

        For the shared Supabase pooler, use session mode
        on port 5432 rather than transaction mode on 6543.
        """

        if self.is_initialized:
            return

        if not self.settings.database_url:
            raise DatabaseConfigurationError(
                "CHESSDNA_DATABASE_URL is not configured."
            )

        raw_url = (
            self.settings.database_url.get_secret_value()
        )

        try:
            database_url = make_url(raw_url)
        except (ArgumentError, ValueError) as exc:
            raise DatabaseConfigurationError(
                "Invalid database connection URL."
            ) from exc

        if database_url.drivername != "postgresql+asyncpg":
            raise DatabaseConfigurationError(
                "The database driver must be "
                "postgresql+asyncpg."
            )

        host = (database_url.host or "").lower()
        port = database_url.port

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

        # The shared transaction pooler does not support
        # the prepared statements used by this asyncpg
        # SQLAlchemy configuration.
        if is_supabase_pooler and port == 6543:
            raise DatabaseConfigurationError(
                "Use the Supabase Session Pooler "
                "(port 5432) for this backend."
            )

        connect_args = {
            "timeout": 10,
            "command_timeout": (
                self.settings.request_timeout_seconds
            ),
        }

        # Require encrypted connections to Supabase.
        if is_supabase:
            connect_args["ssl"] = "require"

        self._engine = create_async_engine(
            database_url,
            echo=False,
            pool_pre_ping=True,
            pool_size=self.settings.database_pool_size,
            max_overflow=(
                self.settings.database_max_overflow
            ),
            pool_timeout=(
                self.settings.database_pool_timeout
            ),
            pool_recycle=1800,
            connect_args=connect_args,
        )

        self._session_factory = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            autoflush=False,
            expire_on_commit=False,
        )

    # --------------------------------------------------------
    # Database Connectivity
    # --------------------------------------------------------

    async def ping(self) -> bool:
        """
        Verify database connectivity.

        Returns True if PostgreSQL responds successfully.

        Connection errors propagate to the caller so
        health checks can distinguish actual failures
        from successful connections.
        """

        async with self.engine.connect() as connection:
            result = await connection.execute(
                text("SELECT 1")
            )

            return result.scalar_one() == 1

    # --------------------------------------------------------
    # Session Management
    # --------------------------------------------------------

    @asynccontextmanager
    async def session(
        self,
    ) -> AsyncIterator[AsyncSession]:
        """
        Provide a session with safe cleanup.

        Usage:

            async with db.session() as session:
                result = await session.execute(query)
                await session.commit()

        Transactions are NOT committed automatically.

        This avoids accidentally persisting incomplete
        changes when business logic fails.

        A failed operation triggers rollback.
        """

        async with self.session_factory() as session:
            try:
                yield session

            except BaseException:
                await session.rollback()
                raise

    # --------------------------------------------------------
    # Shutdown
    # --------------------------------------------------------

    async def close(self) -> None:
        """
        Release database connections during shutdown.

        Safe to call if the engine was never initialized.
        """

        engine = self._engine

        if engine is None:
            return

        self._session_factory = None
        self._engine = None

        await engine.dispose()


# ============================================================
# FastAPI Database Dependency
# ============================================================

async def get_db_session(
    request: Request,
) -> AsyncIterator[AsyncSession]:
    """
    Provide a database session to FastAPI endpoints.

    Expected application state:
        request.app.state.database

    The application lifecycle will initialize this
    DatabaseManager in the next integration step.
    """

    manager = getattr(
        request.app.state,
        "database",
        None,
    )

    if (
        not isinstance(manager, DatabaseManager)
        or not manager.is_initialized
    ):
        raise HTTPException(
            status_code=503,
            detail="Database service is unavailable.",
        )

    async with manager.session() as session:
        yield session
