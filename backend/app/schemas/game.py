
"""
ChessDNA AI — Game API Schemas
=============================

Pydantic v2 models for:
- PGN import results
- Duplicate game reporting
- Paginated chess game history
- Individual game details
- Analysis processing status

Security:
    The client never supplies owner_id.
    Game ownership comes from verified Supabase JWTs.

PGN file contents are received separately as a raw
HTTP request body, not through a JSON schema.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


# ============================================================
# Shared Types
# ============================================================

GameResult = Literal[
    "1-0",
    "0-1",
    "1/2-1/2",
    "*",
]

AnalysisStatus = Literal[
    "pending",
    "processing",
    "completed",
    "failed",
]

ImportStatus = Literal[
    "imported",
    "duplicate",
]


# ============================================================
# Base Schema
# ============================================================

class GameSchema(BaseModel):
    """Common configuration for ChessDNA game schemas."""

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
    )


# ============================================================
# Individual Import Result
# ============================================================

class GameImportItem(GameSchema):
    """
    Outcome for one game inside an uploaded PGN file.

    'imported' means a new database row was created.

    'duplicate' means the authenticated user already
    has a game with the same normalized fingerprint.
    """

    game_number: int = Field(
        ge=1,
    )

    game_id: UUID

    status: ImportStatus

    pgn_sha256: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )


# ============================================================
# Complete Import Response
# ============================================================

class GameImportResponse(GameSchema):
    """Summary of one multi-game PGN import."""

    total_games: int = Field(
        ge=0,
    )

    imported_count: int = Field(
        ge=0,
    )

    duplicate_count: int = Field(
        ge=0,
    )

    games: list[GameImportItem]


# ============================================================
# Game Summary
# ============================================================

class GameSummaryResponse(GameSchema):
    """
    Lightweight game representation for history views.

    The owner's UUID is intentionally not exposed.
    Every database query is already owner-scoped.
    """

    id: UUID

    white_player: str | None = None

    black_player: str | None = None

    result: GameResult

    played_on: date | None = None

    opening_eco: str | None = None

    time_control: str | None = None

    analysis_status: AnalysisStatus

    created_at: datetime


# ============================================================
# Game Detail
# ============================================================

class GameDetailResponse(GameSummaryResponse):
    """
    Full details of one authenticated user's game.

    Includes normalized PGN, headers, source, and
    its duplicate-detection fingerprint.
    """

    source: str

    pgn_text: str

    pgn_sha256: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )

    pgn_headers: dict[str, str]

    updated_at: datetime


# ============================================================
# Paginated Game List
# ============================================================

class GameListResponse(GameSchema):
    """Paginated chess game history."""

    total: int = Field(
        ge=0,
    )

    limit: int = Field(
        ge=1,
        le=100,
    )

    offset: int = Field(
        ge=0,
    )

    has_more: bool

    games: list[GameSummaryResponse]


# ============================================================
# End of Game API Schemas
# ============================================================
