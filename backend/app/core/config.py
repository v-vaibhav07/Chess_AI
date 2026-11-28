
"""
ChessDNA AI — Application Configuration
======================================

Centralized configuration using Pydantic Settings.

Features:
- Environment variable management
- Optional .env file support
- Input validation
- Secure handling of API keys
- Development, test, and production environments
- Configurable CORS origins
- Database and AI service configuration
- Cached settings instance

Environment variables use the CHESSDNA_ prefix.

Example:
    CHESSDNA_ENVIRONMENT=development
    CHESSDNA_DEBUG=false
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import (
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

# config.py -> core -> app -> backend
BACKEND_DIR = Path(__file__).resolve().parents[2]

ENV_FILE = BACKEND_DIR / ".env"


# ------------------------------------------------------------
# Application settings
# ------------------------------------------------------------

class Settings(BaseSettings):
    """
    Strongly typed application configuration.

    Values are loaded from:
        1. Explicit initialization arguments
        2. Environment variables
        3. backend/.env
        4. Default values

    Environment variables take precedence over .env values.
    """

    model_config = SettingsConfigDict(
        env_prefix="CHESSDNA_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --------------------------------------------------------
    # Application
    # --------------------------------------------------------

    app_name: str = "ChessDNA AI"

    app_version: str = "0.1.0"

    environment: Literal[
        "development",
        "test",
        "production",
    ] = "development"

    debug: bool = False

    api_v1_prefix: str = "/api/v1"

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    # --------------------------------------------------------
    # API security and CORS
    # --------------------------------------------------------

    cors_origins: str = (
        "http://localhost:5173,"
        "http://127.0.0.1:5173"
    )

    # --------------------------------------------------------
    # Database
    # --------------------------------------------------------

    # Use SQLAlchemy's asyncpg driver:
    # postgresql+asyncpg://user:password@host:port/db
    #
    # Optional until the database phase.
    database_url: SecretStr | None = None

    database_pool_size: int = Field(
        default=5,
        ge=1,
        le=50,
    )

    database_max_overflow: int = Field(
        default=10,
        ge=0,
        le=100,
    )

    database_pool_timeout: int = Field(
        default=30,
        ge=1,
        le=120,
    )

    # --------------------------------------------------------
    # Supabase
    # --------------------------------------------------------

    supabase_url: str | None = None

    supabase_anon_key: SecretStr | None = None

    # For verification of Supabase authentication tokens.
    # JWT verification will be implemented in the auth phase.
    supabase_jwks_url: str | None = None

    supabase_jwt_audience: str = "authenticated"

    # --------------------------------------------------------
    # Chess engine
    # --------------------------------------------------------

    # Local path to the Stockfish executable.
    # No engine is required for the health endpoint.
    stockfish_path: Path | None = None

    stockfish_depth: int = Field(
        default=12,
        ge=1,
        le=40,
    )

    stockfish_threads: int = Field(
        default=1,
        ge=1,
        le=16,
    )

    # --------------------------------------------------------
    # LLM provider
    # --------------------------------------------------------

    llm_provider: Literal[
        "none",
        "openai",
        "gemini",
    ] = "none"

    llm_model: str | None = None

    openai_api_key: SecretStr | None = None

    gemini_api_key: SecretStr | None = None

    # --------------------------------------------------------
    # Request limits
    # --------------------------------------------------------

    request_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=120,
    )

    max_pgn_upload_mb: int = Field(
        default=10,
        ge=1,
        le=100,
    )

    # --------------------------------------------------------
    # Background analysis settings
    # --------------------------------------------------------

    analysis_max_concurrent_jobs: int = Field(
        default=2,
        ge=1,
        le=16,
    )

    # --------------------------------------------------------
    # Validators
    # --------------------------------------------------------

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(
        cls,
        value: str,
    ) -> str:
        """
        Validate and normalize allowed frontend origins.

        CORS origins must be explicit HTTP(S) origins.

        Examples:
            http://localhost:5173
            https://chessdna.example.com

        Wildcards, paths, and credentials are rejected.
        """
        origins = [
            origin.strip().rstrip("/")
            for origin in value.split(",")
            if origin.strip()
        ]

        if not origins:
            raise ValueError(
                "At least one CORS origin is required."
            )

        normalized = []

        for origin in origins:
            if "*" in origin:
                raise ValueError(
                    "Wildcard CORS origins are not allowed."
                )

            parsed = urlsplit(origin)

            if parsed.scheme not in ("http", "https"):
                raise ValueError(
                    f"Invalid CORS origin scheme: {origin}"
                )

            if not parsed.hostname:
                raise ValueError(
                    f"Invalid CORS origin host: {origin}"
                )

            # This also validates the port if supplied.
            _ = parsed.port

            if parsed.username or parsed.password:
                raise ValueError(
                    "CORS origins cannot contain credentials."
                )

            if parsed.path or parsed.query or parsed.fragment:
                raise ValueError(
                    f"CORS origin cannot contain a path, "
                    f"query, or fragment: {origin}"
                )

            normalized.append(origin)

        # Remove duplicates while preserving order.
        unique_origins = list(dict.fromkeys(normalized))

        return ",".join(unique_origins)

    @field_validator("database_url")
    @classmethod
    def validate_database_url(
        cls,
        value: SecretStr | None,
    ) -> SecretStr | None:
        """
        Require an async SQLAlchemy PostgreSQL connection URL.

        Database configuration is optional during initial setup.
        """

        if value is None:
            return None

        url = value.get_secret_value().strip()

        if not url:
            return None

        if not url.startswith("postgresql+asyncpg://"):
            raise ValueError(
                "Database URL must start with "
                "'postgresql+asyncpg://'."
            )

        return SecretStr(url)

    @model_validator(mode="after")
    def validate_environment(self) -> "Settings":
        """Prevent unsafe debug configuration in production."""

        if self.environment == "production" and self.debug:
            raise ValueError(
                "Debug mode must be disabled in production."
            )

        return self

    # --------------------------------------------------------
    # Computed configuration helpers
    # --------------------------------------------------------

    @property
    def allowed_origins(self) -> list[str]:
        """Return normalized CORS origins as a list."""

        return self.cors_origins.split(",")

    @property
    def is_production(self) -> bool:
        """Check whether the application runs in production."""

        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        """Check whether the application runs in development."""

        return self.environment == "development"

    @property
    def database_configured(self) -> bool:
        """Check whether the database URL is available."""

        return self.database_url is not None

    @property
    def stockfish_configured(self) -> bool:
        """Check whether a Stockfish path was configured."""

        return self.stockfish_path is not None


# ------------------------------------------------------------
# Cached settings factory
# ------------------------------------------------------------

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached Settings instance.

    Settings are validated once per application process.

    Example:
        settings = get_settings()
        print(settings.app_name)
    """
    return Settings()
