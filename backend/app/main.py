
"""
ChessDNA AI — FastAPI Application
================================

Production-oriented application entry point.

Responsibilities:
- Validated application configuration
- Application factory
- Async database lifecycle management
- API versioning
- CORS and security headers
- Request tracking
- Structured error responses
- Graceful application shutdown

Run:
    python -m uvicorn app.main:app --reload --port 8000
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.db.session import DatabaseManager


# ============================================================
# Logging Configuration
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
)

logger = logging.getLogger("chessdna.api")


# ============================================================
# API Response Schemas
# ============================================================

class RootResponse(BaseModel):
    """Public application information."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    description: str
    environment: str
    api_prefix: str
    documentation: str


# ============================================================
# Application Lifecycle
# ============================================================

@asynccontextmanager
async def lifespan(
    application: FastAPI,
) -> AsyncIterator[None]:
    """
    Manage application startup and shutdown.

    Startup:
        - Access validated settings.
        - Initialize the database engine if configured.
        - Prepare application resources.

    Shutdown:
        - Dispose of the database connection pool.
        - Release managed resources.

    Engine creation does not establish a connection.
    The readiness endpoint verifies connectivity.

    The API remains available without a database during
    initial local development, but readiness returns 503.
    """

    settings: Settings = application.state.settings

    database: DatabaseManager = (
        application.state.database
    )

    logger.info(
        "Starting service=%s version=%s environment=%s",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )

    try:
        if database.is_configured:
            database.initialize()

            logger.info(
                "Database engine initialized"
            )

        else:
            logger.warning(
                "Database is not configured. "
                "Database readiness will remain unavailable."
            )

        yield

    finally:
        logger.info(
            "Releasing application resources"
        )

        await database.close()

        logger.info(
            "Shutting down service=%s",
            settings.app_name,
        )


# ============================================================
# FastAPI Application Factory
# ============================================================

def create_app(
    settings: Settings | None = None,
) -> FastAPI:
    """
    Create an isolated FastAPI application instance.

    Passing explicit settings enables controlled testing.

    Each application instance owns its own database
    manager and SQLAlchemy connection pool.
    """

    if settings is None:
        settings = get_settings()

    logger.setLevel(settings.log_level)

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "ChessDNA AI — Agentic chess intelligence, "
            "personalized training, semantic position "
            "retrieval, and intelligent chess coaching."
        ),
        debug=settings.debug,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # --------------------------------------------------------
    # Application Services
    # --------------------------------------------------------

    application.state.settings = settings

    application.state.database = DatabaseManager(
        settings=settings
    )

    # --------------------------------------------------------
    # CORS Configuration
    # --------------------------------------------------------

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=[
            "GET",
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
            "OPTIONS",
        ],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
        ],
        expose_headers=[
            "X-Request-ID",
        ],
    )

    # --------------------------------------------------------
    # HTTP Request Middleware
    # --------------------------------------------------------

    @application.middleware("http")
    async def request_middleware(
        request: Request,
        call_next,
    ):
        """
        Track requests and add basic security headers.

        A new request ID is generated on the server.

        We intentionally avoid logging:
        - Authorization tokens
        - Request bodies
        - Database credentials
        - API keys
        """

        request_id = uuid4().hex

        request.state.request_id = request_id

        started_at = perf_counter()

        try:
            response = await call_next(request)

        except Exception:
            logger.exception(
                "Unhandled request error | "
                "request_id=%s | method=%s | path=%s",
                request_id,
                request.method,
                request.url.path,
            )

            response = JSONResponse(
                status_code=500,
                content={
                    "detail": (
                        "Internal server error."
                    ),
                    "request_id": request_id,
                },
            )

        duration_ms = (
            perf_counter() - started_at
        ) * 1000

        # Request tracing
        response.headers["X-Request-ID"] = (
            request_id
        )

        # Prevent MIME-type sniffing
        response.headers[
            "X-Content-Type-Options"
        ] = "nosniff"

        # Limit referrer information
        response.headers[
            "Referrer-Policy"
        ] = "no-referrer"

        logger.info(
            "HTTP %s %s | status=%s | "
            "duration_ms=%.2f | request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )

        return response

    # --------------------------------------------------------
    # Application Root
    # --------------------------------------------------------

    @application.get(
        "/",
        response_model=RootResponse,
        tags=["System"],
        summary="Application information",
    )
    async def root() -> RootResponse:
        """
        Return public application metadata.

        Avoid exposing infrastructure credentials,
        internal connection strings, or other secrets.
        """

        return RootResponse(
            name=settings.app_name,
            version=settings.app_version,
            description=(
                "Agentic chess intelligence and "
                "personalized chess training."
            ),
            environment=settings.environment,
            api_prefix=settings.api_v1_prefix,
            documentation="/docs",
        )

    # --------------------------------------------------------
    # Versioned API Registration
    # --------------------------------------------------------

    application.include_router(
        api_router,
        prefix=settings.api_v1_prefix,
    )

    logger.info(
        "Registered API router prefix=%s",
        settings.api_v1_prefix,
    )

    return application


# ============================================================
# Application Entry Point
# ============================================================

app = create_app()
