
"""
ChessDNA AI — Chess Game API
============================

Authenticated chess game management.

Routes:
    POST /games/import/pgn
    GET  /games
    GET  /games/{game_id}

Features:
- Verified Supabase JWT identity
- Bounded raw PGN uploads
- Legal move validation through python-chess
- Multiple games per upload
- Owner-scoped PostgreSQL persistence
- Race-safe duplicate detection
- Transactional imports
- Paginated game history
- Individual game retrieval

Security:
- User identity is never client-controlled.
- File upload size is checked while reading.
- PGN validation occurs before database writes.
- No database exception details are returned.
- Every read is filtered by the authenticated user.
- Unrecognized content types are rejected.

This module does not invoke Stockfish. Newly imported
games begin with analysis_status='pending'.
"""

from __future__ import annotations

import logging
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)

from sqlalchemy import (
    func,
    select,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from starlette.concurrency import run_in_threadpool

from app.api.dependencies import CurrentUser
from app.db.models import (
    ChessGame,
    UserProfile,
)
from app.db.session import get_db_session

from app.schemas.game import (
    GameDetailResponse,
    GameImportItem,
    GameImportResponse,
    GameListResponse,
    GameSummaryResponse,
)

from app.services.pgn_parser import (
    DEFAULT_LIMITS,
    PGNImportError,
    PGNLimitError,
    ParsedGame,
    parse_pgn,
)


# ============================================================
# Router and Database Dependency
# ============================================================

router = APIRouter()

logger = logging.getLogger(
    "chessdna.games"
)

DBSession = Annotated[
    AsyncSession,
    Depends(get_db_session),
]


# ============================================================
# Import Configuration
# ============================================================

MAX_UPLOAD_BYTES = DEFAULT_LIMITS.max_bytes

ALLOWED_CONTENT_TYPES = frozenset({
    "application/x-chess-pgn",
    "application/pgn",
    "application/octet-stream",
    "text/plain",
})


# ============================================================
# HTTP Error Helpers
# ============================================================

def database_unavailable() -> HTTPException:
    """Return a sanitized database failure."""

    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Game storage is temporarily unavailable.",
    )


def game_not_found() -> HTTPException:
    """Return the same response for missing or foreign games."""

    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Chess game not found.",
    )


def profile_required() -> HTTPException:
    """Require profile creation before importing games."""

    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=(
            "Create your player profile before "
            "importing chess games."
        ),
    )


# ============================================================
# Request Body Reader
# ============================================================

async def read_pgn_body(
    request: Request,
) -> bytes:
    """
    Read a raw PGN upload with an enforced byte limit.

    Unlike request.body(), streaming lets us reject
    oversized uploads without first accumulating
    an unrestricted amount of data in memory.

    Supported media types:
        application/x-chess-pgn
        application/pgn
        application/octet-stream
        text/plain

    The PGN parser handles UTF-8 validation.
    """

    content_type = (
        request.headers.get(
            "content-type",
            "",
        )
        .split(";", maxsplit=1)[0]
        .strip()
        .lower()
    )

    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported content type. "
                "Send raw PGN bytes as "
                "application/x-chess-pgn."
            ),
        )

    # An early Content-Length check is an optimization.
    # The stream limit below remains authoritative.
    declared_size = request.headers.get(
        "content-length"
    )

    if declared_size is not None:
        try:
            size = int(declared_size)

        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid Content-Length header.",
            ) from None

        if size < 0:
            raise HTTPException(
                status_code=400,
                detail="Invalid Content-Length header.",
            )

        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="PGN upload exceeds the size limit.",
            )

    buffer = bytearray()

    async for chunk in request.stream():
        if len(buffer) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="PGN upload exceeds the size limit.",
            )

        buffer.extend(chunk)

    if not buffer:
        raise HTTPException(
            status_code=422,
            detail="PGN upload is empty.",
        )

    return bytes(buffer)


# ============================================================
# Database Helpers
# ============================================================

async def ensure_player_profile(
    session: AsyncSession,
    user_id: UUID,
) -> None:
    """
    Require an existing authenticated player profile.

    This is an authorization-related prerequisite
    and also avoids a database foreign-key failure.
    """

    statement = (
        select(UserProfile.id)
        .where(UserProfile.id == user_id)
    )

    result = await session.execute(statement)

    if result.scalar_one_or_none() is None:
        raise profile_required()


async def insert_game_or_find_duplicate(
    session: AsyncSession,
    owner_id: UUID,
    game: ParsedGame,
) -> GameImportItem:
    """
    Insert a game or identify an existing duplicate.

    A unique constraint on:
        (owner_id, pgn_sha256)

    prevents duplicate rows for the same user.

    Conflict handling occurs inside PostgreSQL,
    not through an unsafe check-then-insert sequence.
    """

    statement = (
        insert(ChessGame)
        .values(
            owner_id=owner_id,
            source="pgn_upload",
            pgn_text=game.pgn_text,
            pgn_sha256=game.pgn_sha256,
            white_player=game.white_player,
            black_player=game.black_player,
            result=game.result,
            played_on=game.played_on,
            opening_eco=game.opening_eco,
            time_control=game.time_control,
            pgn_headers=game.headers,
            analysis_status="pending",
        )
        .on_conflict_do_nothing(
            index_elements=[
                "owner_id",
                "pgn_sha256",
            ]
        )
        .returning(ChessGame.id)
    )

    result = await session.execute(statement)

    inserted_id = result.scalar_one_or_none()

    if inserted_id is not None:
        return GameImportItem(
            game_number=game.game_number,
            game_id=inserted_id,
            status="imported",
            pgn_sha256=game.pgn_sha256,
        )

    # Another game with this fingerprint already
    # exists for this exact authenticated owner.
    existing_statement = (
        select(ChessGame.id)
        .where(
            ChessGame.owner_id == owner_id,
            ChessGame.pgn_sha256 == game.pgn_sha256,
        )
    )

    existing_result = await session.execute(
        existing_statement
    )

    existing_id = (
        existing_result.scalar_one_or_none()
    )

    if existing_id is None:
        # An unexpected database consistency condition.
        # Abort the import instead of returning a fake ID.
        raise RuntimeError(
            "Duplicate game could not be resolved."
        )

    return GameImportItem(
        game_number=game.game_number,
        game_id=existing_id,
        status="duplicate",
        pgn_sha256=game.pgn_sha256,
    )


# ============================================================
# Import PGN Games
# ============================================================

@router.post(
    "/import/pgn",
    response_model=GameImportResponse,
    status_code=status.HTTP_200_OK,
    summary="Import chess games from PGN",
    description=(
        "Upload a raw UTF-8 PGN file. "
        "Supports multiple games and avoids "
        "duplicate imports for the same user."
    ),
    responses={
        401: {
            "description": "Authentication required.",
        },
        409: {
            "description": (
                "The authenticated user must first "
                "create a player profile."
            ),
        },
        413: {
            "description": "PGN upload is too large.",
        },
        415: {
            "description": "Unsupported content type.",
        },
        422: {
            "description": "Invalid PGN content.",
        },
        503: {
            "description": "Database unavailable.",
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/x-chess-pgn": {
                    "schema": {
                        "type": "string",
                        "format": "binary",
                        "description": (
                            "A UTF-8 PGN file, maximum 2 MB."
                        ),
                    },
                },
                "text/plain": {
                    "schema": {
                        "type": "string",
                        "description": (
                            "PGN text containing one "
                            "or more games."
                        ),
                    },
                },
            },
        },
    },
)
async def import_pgn_games(
    request: Request,
    current_user: CurrentUser,
    session: DBSession,
) -> GameImportResponse:
    """
    Parse and persist one or more PGN games.

    All games must validate before any insert begins.

    The import commits once after processing the
    complete file. Database failures roll back all
    new rows from this request.

    Existing duplicates are reported rather than
    inserted again.
    """

    raw_pgn = await read_pgn_body(request)

    # Parsing is synchronous and potentially CPU-heavy.
    # Move it away from the FastAPI event-loop thread.
    try:
        parsed_games = await run_in_threadpool(
            parse_pgn,
            raw_pgn,
        )

    except PGNLimitError as exc:
        raise HTTPException(
            status_code=413,
            detail=str(exc),
        ) from None

    except PGNImportError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from None

    try:
        await ensure_player_profile(
            session,
            current_user.id,
        )

        items: list[GameImportItem] = []

        for parsed_game in parsed_games:
            item = await insert_game_or_find_duplicate(
                session=session,
                owner_id=current_user.id,
                game=parsed_game,
            )

            items.append(item)

        # All newly inserted games are committed together.
        await session.commit()

    except HTTPException:
        await session.rollback()
        raise

    except (SQLAlchemyError, RuntimeError) as exc:
        await session.rollback()

        logger.warning(
            "Chess game import database failure | "
            "error_type=%s",
            type(exc).__name__,
        )

        raise database_unavailable() from None

    imported_count = sum(
        item.status == "imported"
        for item in items
    )

    duplicate_count = (
        len(items) - imported_count
    )

    logger.info(
        "PGN import completed | "
        "imported=%d duplicates=%d",
        imported_count,
        duplicate_count,
    )

    return GameImportResponse(
        total_games=len(items),
        imported_count=imported_count,
        duplicate_count=duplicate_count,
        games=items,
    )


# ============================================================
# List My Chess Games
# ============================================================

@router.get(
    "",
    response_model=GameListResponse,
    summary="List my chess games",
    description=(
        "Retrieve the authenticated user's saved "
        "chess games, newest first."
    ),
)
async def list_my_games(
    current_user: CurrentUser,
    session: DBSession,
    limit: Annotated[
        int,
        Query(ge=1, le=100),
    ] = 20,
    offset: Annotated[
        int,
        Query(ge=0, le=1_000_000),
    ] = 0,
) -> GameListResponse:
    """
    Return paginated history for one verified user.

    Database ownership filters are mandatory.
    """

    try:
        count_statement = (
            select(func.count())
            .select_from(ChessGame)
            .where(
                ChessGame.owner_id == current_user.id
            )
        )

        count_result = await session.execute(
            count_statement
        )

        total = (
            count_result.scalar_one()
        )

        games_statement = (
            select(ChessGame)
            .where(
                ChessGame.owner_id == current_user.id
            )
            .order_by(
                ChessGame.created_at.desc(),
                ChessGame.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )

        games_result = await session.execute(
            games_statement
        )

        games = (
            games_result.scalars().all()
        )

        summaries = [
            GameSummaryResponse.model_validate(
                game
            )
            for game in games
        ]

    except SQLAlchemyError as exc:
        logger.warning(
            "Game listing failed | error_type=%s",
            type(exc).__name__,
        )

        raise database_unavailable() from None

    return GameListResponse(
        total=total,
        limit=limit,
        offset=offset,
        has_more=(
            offset + len(summaries) < total
        ),
        games=summaries,
    )


# ============================================================
# Retrieve One Chess Game
# ============================================================

@router.get(
    "/{game_id}",
    response_model=GameDetailResponse,
    summary="Get my chess game",
    responses={
        404: {
            "description": (
                "Game not found or does not belong "
                "to the authenticated user."
            ),
        },
    },
)
async def get_my_game(
    game_id: UUID,
    current_user: CurrentUser,
    session: DBSession,
) -> GameDetailResponse:
    """
    Retrieve a single game owned by the current user.

    Other users' games return HTTP 404, preventing
    disclosure of game existence.
    """

    statement = (
        select(ChessGame)
        .where(
            ChessGame.id == game_id,
            ChessGame.owner_id == current_user.id,
        )
    )

    try:
        result = await session.execute(statement)

        game = result.scalar_one_or_none()

    except SQLAlchemyError as exc:
        logger.warning(
            "Game lookup failed | error_type=%s",
            type(exc).__name__,
        )

        raise database_unavailable() from None

    if game is None:
        raise game_not_found()

    return GameDetailResponse.model_validate(
        game
    )


# ============================================================
# End of Chess Game API
# ============================================================
