"""ChessDNA AI API v1 routes and bounded Chess.com public-game discovery.

Chess.com is an independent service; ChessDNA is not affiliated with it.
No Chess.com credentials are requested. Owner authentication is via Supabase.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime
from uuid import UUID
import logging
import os
import re
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.api.dependencies import CurrentUser
from app.core.config import Settings
from app.db.models import configure_database_mappers
from app.db.session import DatabaseManager, get_db_session
from sqlalchemy import text as sql_text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

configure_database_mappers()

from app.api.v1.endpoints.players import router as players_router
from app.api.v1.endpoints.games import router as games_router
from app.api.v1.endpoints.analysis import router as analysis_router

api_router = APIRouter()
logger = logging.getLogger('chessdna.api.router')


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra='forbid')
    status: Literal['ok'] = Field(description='Application is responding.')
    service: str
    version: str


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(extra='forbid')
    status: Literal['ready']
    service: str
    version: str
    database: Literal['connected']


def database_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail='Database is not ready.',
        headers={'Retry-After': '5', 'Cache-Control': 'no-store'},
    )


@api_router.get('/health/live', response_model=HealthResponse, tags=['Health'], summary='Application liveness check')
async def health_live(request: Request, response: Response) -> HealthResponse:
    settings: Settings = request.app.state.settings
    response.headers['Cache-Control'] = 'no-store'
    return HealthResponse(status='ok', service=settings.app_name, version=settings.app_version)


@api_router.get('/health/ready', response_model=ReadinessResponse, tags=['Health'], summary='PostgreSQL database readiness')
async def health_ready(request: Request, response: Response) -> ReadinessResponse:
    settings: Settings = request.app.state.settings
    database = getattr(request.app.state, 'database', None)
    if not isinstance(database, DatabaseManager) or not database.is_initialized:
        raise database_unavailable()
    try:
        connected = await asyncio.wait_for(
            database.ping(), timeout=min(settings.request_timeout_seconds, 5.0)
        )
    except Exception as exc:
        logger.warning('Database readiness failed | error_type=%s', type(exc).__name__)
        raise database_unavailable() from None
    if not connected:
        raise database_unavailable()
    response.headers['Cache-Control'] = 'no-store'
    return ReadinessResponse(
        status='ready', service=settings.app_name,
        version=settings.app_version, database='connected',
    )


api_router.include_router(
    players_router, prefix='/players', tags=['Players'],
    responses={401: {'description': 'Authentication required.'},
               503: {'description': 'Backend service unavailable.'}},
)
api_router.include_router(
    games_router, prefix='/games', tags=['Games'],
    responses={401: {'description': 'Authentication required.'},
               503: {'description': 'Game storage unavailable.'}},
)
api_router.include_router(
    analysis_router, prefix='/analysis', tags=['Analysis'],
    responses={401: {'description': 'Authentication required.'},
               503: {'description': 'Analysis engine or storage unavailable.'}},
)


# ----------------------------------------------------------------------
# Chess.com public-data integration: ONLY fixed provider host and paths.
# ----------------------------------------------------------------------
USERNAME_RE = re.compile(r'^[A-Za-z0-9_-]{3,25}$')
ARCHIVE_RE = re.compile(
    r'^https://api\.chess\.com/pub/player/[A-Za-z0-9_-]{3,25}/games/(\d{4})/(\d{2})/?$'
)
PROVIDER = 'https://api.chess.com'
MAX_ARCHIVES_TO_SCAN = 3
MAX_PROVIDER_BYTES = 5 * 1024 * 1024


class ChessComGame(BaseModel):
    pgn: str
    url: str | None = None
    white: str
    black: str
    time_class: str
    end_time: int | None = None


class ChessComRecentResponse(BaseModel):
    username: str
    games: list[ChessComGame]
    scanned_archives: int
    note: str = 'Public completed standard-chess games; ChessDNA is not affiliated with Chess.com.'


async def get_provider_json(client: httpx.AsyncClient, path: str) -> dict:
    """Bounded reads; never follows provider-controlled redirects or archive URLs."""
    try:
        async with client.stream('GET', f'{PROVIDER}{path}', follow_redirects=False) as response:
            if response.status_code == 404:
                raise HTTPException(404, 'Chess.com user or archive not found.')
            if response.status_code == 429:
                raise HTTPException(429, 'Chess.com is rate limiting requests; try later.')
            if response.status_code != 200:
                raise HTTPException(502, 'Chess.com public API is temporarily unavailable.')
            size = 0
            chunks: list[bytes] = []
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > MAX_PROVIDER_BYTES:
                    raise HTTPException(502, 'Chess.com archive is too large for this request.')
                chunks.append(chunk)
            try:
                import json
                result = json.loads(b''.join(chunks))
            except (ValueError, UnicodeError):
                raise HTTPException(502, 'Chess.com returned invalid game data.') from None
            if not isinstance(result, dict):
                raise HTTPException(502, 'Unexpected Chess.com response format.')
            return result
    except httpx.RequestError:
        raise HTTPException(502, 'Could not contact Chess.com public API.') from None


@api_router.get(
    '/chesscom/recent', response_model=ChessComRecentResponse, tags=['Chess.com'],
    summary='Fetch recent public Chess.com games for manual import',
    description='Fetches a small set of public completed standard games. Does not save or analyze them.',
)
async def chesscom_recent(
    current_user: CurrentUser,
    username: Annotated[str, Query(min_length=3, max_length=25)],
    limit: Annotated[int, Query(ge=1, le=10)] = 10,
) -> ChessComRecentResponse:
    # Authentication dependency executes before any provider request.
    _ = current_user
    normalized = username.strip().lower()
    if not USERNAME_RE.fullmatch(normalized):
        raise HTTPException(422, 'Invalid Chess.com username.')

    agent = os.environ.get('CHESSDNA_CHESSCOM_USER_AGENT', 'ChessDNA-AI/0.1 (independent development project)')
    headers = {'User-Agent': agent, 'Accept': 'application/json'}
    async with httpx.AsyncClient(timeout=httpx.Timeout(12), headers=headers) as client:
        archive_data = await get_provider_json(
            client, f'/pub/player/{normalized}/games/archives'
        )
        raw_archives = archive_data.get('archives')
        if not isinstance(raw_archives, list):
            raise HTTPException(502, 'Chess.com archive listing was invalid.')

        months: list[tuple[int, int]] = []
        for url in raw_archives:
            if not isinstance(url, str):
                continue
            match = ARCHIVE_RE.fullmatch(url)
            if match:
                year, month = int(match.group(1)), int(match.group(2))
                if 2000 <= year <= 2100 and 1 <= month <= 12:
                    months.append((year, month))
        months = sorted(set(months), reverse=True)[:MAX_ARCHIVES_TO_SCAN]
        selected: list[ChessComGame] = []
        scanned = 0
        for year, month in months:
            scanned += 1
            data = await get_provider_json(
                client, f'/pub/player/{normalized}/games/{year}/{month:02d}'
            )
            raw_games = data.get('games')
            if not isinstance(raw_games, list):
                raise HTTPException(502, 'Chess.com monthly archive format was invalid.')
            # Latest completed games first; no engine analysis for ongoing games.
            ordered = sorted(
                (g for g in raw_games if isinstance(g, dict)),
                key=lambda g: g.get('end_time') if isinstance(g.get('end_time'), int) else 0,
                reverse=True,
            )
            for game in ordered:
                pgn = game.get('pgn')
                white = game.get('white')
                black = game.get('black')
                rules = game.get('rules', 'chess')
                if not isinstance(pgn, str) or not 16 <= len(pgn.encode('utf-8')) <= 120_000:
                    continue
                if rules != 'chess' or not isinstance(white, dict) or not isinstance(black, dict):
                    continue
                w_name, b_name = white.get('username'), black.get('username')
                if not isinstance(w_name, str) or not isinstance(b_name, str):
                    continue
                if normalized not in (w_name.lower(), b_name.lower()):
                    continue
                # Restrict results to games with a published final result.
                if '[Result "1-0"]' not in pgn and '[Result "0-1"]' not in pgn and '[Result "1/2-1/2"]' not in pgn:
                    continue
                selected.append(ChessComGame(
                    pgn=pgn,
                    url=game.get('url') if isinstance(game.get('url'), str) and game['url'].startswith('https://www.chess.com/') else None,
                    white=w_name, black=b_name,
                    time_class=str(game.get('time_class', 'unknown'))[:32],
                    end_time=game.get('end_time') if isinstance(game.get('end_time'), int) else None,
                ))
                if len(selected) >= limit:
                    break
            if len(selected) >= limit:
                break

    return ChessComRecentResponse(username=normalized, games=selected, scanned_archives=scanned)


# ----------------------------------------------------------------------
# Training progress API — owner scoped, revisioned, and bounded.
# ----------------------------------------------------------------------

TRAINING_ID_PATTERN = re.compile(r"^[0-9a-f-]{36}:[1-9]\d{0,3}$", re.I)
TRAINING_SIGNATURE_PATTERN = re.compile(r"^[a-f0-9]{8}-\d{1,5}$", re.I)
MAX_TRAINING_BYTES = 100_000
MAX_TRAINING_EXERCISES = 300
MAX_TRAINING_HISTORY = 80


class TrainingExerciseRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')
    signature: str = Field(min_length=10, max_length=14)
    attempts: int = Field(ge=0, le=100_000)
    matches: int = Field(ge=0, le=100_000)
    reveals: int = Field(ge=0, le=100_000)
    lastOutcome: Literal['matched', 'different', 'revealed']
    updatedAt: str = Field(min_length=10, max_length=30)

    @field_validator('signature')
    @classmethod
    def check_signature(cls, value: str) -> str:
        if not TRAINING_SIGNATURE_PATTERN.fullmatch(value):
            raise ValueError('Invalid exercise signature.')
        return value

    @field_validator('updatedAt')
    @classmethod
    def check_updated_at(cls, value: str) -> str:
        try:
            datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError:
            raise ValueError('Invalid training timestamp.') from None
        return value

    @model_validator(mode='after')
    def valid_counts(self):
        if self.matches > self.attempts:
            raise ValueError('Matched moves cannot exceed total attempts.')
        return self


class TrainingHistoryRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')
    puzzleId: str = Field(max_length=45)
    signature: str = Field(max_length=14)
    outcome: Literal['matched', 'different', 'revealed']
    at: str = Field(min_length=10, max_length=30)
    moveSan: str | None = Field(default=None, max_length=16)

    @field_validator('puzzleId')
    @classmethod
    def check_puzzle_id(cls, value: str) -> str:
        if not TRAINING_ID_PATTERN.fullmatch(value):
            raise ValueError('Invalid exercise ID.')
        return value

    @field_validator('signature')
    @classmethod
    def check_signature(cls, value: str) -> str:
        if not TRAINING_SIGNATURE_PATTERN.fullmatch(value):
            raise ValueError('Invalid exercise signature.')
        return value

    @field_validator('at')
    @classmethod
    def check_time(cls, value: str) -> str:
        try:
            datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError:
            raise ValueError('Invalid practice timestamp.') from None
        return value


class TrainingProgressDocument(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: Literal[1]
    userId: UUID
    exercises: dict[str, TrainingExerciseRecord] = Field(default_factory=dict)
    history: list[TrainingHistoryRecord] = Field(default_factory=list, max_length=MAX_TRAINING_HISTORY)

    @model_validator(mode='after')
    def valid_ids(self):
        if len(self.exercises) > MAX_TRAINING_EXERCISES:
            raise ValueError('Too many stored exercises.')
        for puzzle_id in self.exercises:
            if not TRAINING_ID_PATTERN.fullmatch(puzzle_id):
                raise ValueError('Invalid exercise ID.')
        return self


class TrainingProgressResponse(BaseModel):
    progress: TrainingProgressDocument
    revision: int = Field(ge=0)


class TrainingProgressWrite(BaseModel):
    model_config = ConfigDict(extra='forbid')
    progress: TrainingProgressDocument
    expected_revision: int = Field(ge=0, le=2_147_483_646)


TrainingSession = Annotated[AsyncSession, Depends(get_db_session)]


def empty_training_document(user_id: UUID) -> TrainingProgressDocument:
    return TrainingProgressDocument(version=1, userId=user_id, exercises={}, history=[])


def training_unavailable() -> HTTPException:
    return HTTPException(503, 'Training progress storage is temporarily unavailable.')


@api_router.get(
    '/training/progress', response_model=TrainingProgressResponse, tags=['Training'],
    summary='Get my cloud training history',
)
async def get_training_progress(
    current_user: CurrentUser,
    session: TrainingSession,
    response: Response,
) -> TrainingProgressResponse:
    response.headers['Cache-Control'] = 'no-store'
    try:
        result = await session.execute(
            sql_text(
                'SELECT progress, revision FROM public.training_progress '
                'WHERE user_id = :owner_id'
            ),
            {'owner_id': current_user.id},
        )
        row = result.mappings().one_or_none()
        if row is None:
            return TrainingProgressResponse(
                progress=empty_training_document(current_user.id), revision=0,
            )
        stored = row['progress']
        if isinstance(stored, str):
            stored = json.loads(stored)
        document = TrainingProgressDocument.model_validate(stored)
        if document.userId != current_user.id:
            raise ValueError('Stored training progress has mismatched ownership.')
        return TrainingProgressResponse(progress=document, revision=row['revision'])
    except (SQLAlchemyError, ValueError, TypeError, KeyError) as exc:
        logger.warning('Training progress read failed | type=%s', type(exc).__name__)
        raise training_unavailable() from None


@api_router.put(
    '/training/progress', response_model=TrainingProgressResponse, tags=['Training'],
    summary='Save my training progress with optimistic revision check',
    responses={409: {'description': 'Refresh to resolve a newer cloud revision.'}},
)
async def put_training_progress(
    body: TrainingProgressWrite,
    current_user: CurrentUser,
    session: TrainingSession,
    response: Response,
) -> TrainingProgressResponse:
    response.headers['Cache-Control'] = 'no-store'
    if body.progress.userId != current_user.id:
        raise HTTPException(403, 'Training progress owner does not match this session.')

    encoded = json.dumps(
        body.progress.model_dump(mode='json'), separators=(',', ':'), ensure_ascii=False,
    )
    if len(encoded.encode('utf-8')) > MAX_TRAINING_BYTES:
        raise HTTPException(413, 'Training history exceeds the allowed storage size.')

    try:
        if body.expected_revision == 0:
            # Initial creation never overwrites an existing cloud document.
            statement = sql_text(
                'INSERT INTO public.training_progress (user_id, progress, revision) '
                'VALUES (:owner_id, CAST(:payload AS jsonb), 1) '
                'ON CONFLICT (user_id) DO NOTHING RETURNING revision'
            )
            params = {'owner_id': current_user.id, 'payload': encoded}
        else:
            # A simultaneous save by a second device cannot be overwritten.
            statement = sql_text(
                'UPDATE public.training_progress '
                'SET progress = CAST(:payload AS jsonb), '
                'revision = revision + 1, updated_at = now() '
                'WHERE user_id = :owner_id AND revision = :expected_revision '
                'RETURNING revision'
            )
            params = {
                'owner_id': current_user.id, 'payload': encoded,
                'expected_revision': body.expected_revision,
            }
        result = await session.execute(statement, params)
        new_revision = result.scalar_one_or_none()
        if new_revision is None:
            await session.rollback()
            raise HTTPException(
                409,
                'Cloud training progress changed. Refresh and merge the newer history before saving.',
            )
        await session.commit()
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        await session.rollback()
        logger.warning('Training progress write failed | type=%s', type(exc).__name__)
        raise training_unavailable() from None

    return TrainingProgressResponse(progress=body.progress, revision=new_revision)
