
"""
ChessDNA AI — Player Profile Endpoints
======================================

Authenticated endpoints:

POST   /api/v1/players/me
GET    /api/v1/players/me
PATCH  /api/v1/players/me

Responsibilities:
- Create authenticated player profiles
- Retrieve the current player's profile
- Update validated profile information
- Enforce user-scoped database queries
- Handle duplicate profile creation

Architecture:
    This module DEFINES endpoints only.

    app.api.v1.router is responsible for
    registering this module's router.

Security:
    User identity comes from a verified JWT.
    Never accept arbitrary user IDs from clients.
"""

from __future__ import annotations

import logging
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import CurrentUser
from app.db.models import UserProfile
from app.db.session import get_db_session

from app.schemas.player import (
    PlayerProfileCreate,
    PlayerProfileResponse,
    PlayerProfileUpdate,
)


# ============================================================
# Router and Dependencies
# ============================================================

router = APIRouter()

logger = logging.getLogger("chessdna.players")

DBSession = Annotated[
    AsyncSession,
    Depends(get_db_session),
]


# ============================================================
# Database Helpers
# ============================================================

async def find_own_profile(
    session: AsyncSession,
    user_id: UUID,
) -> UserProfile | None:
    """
    Retrieve the authenticated user's profile.

    user_id must originate from the verified
    authentication dependency.

    This query never returns another user's profile.
    """

    statement = (
        select(UserProfile)
        .where(UserProfile.id == user_id)
    )

    result = await session.execute(statement)

    return result.scalar_one_or_none()


def profile_not_found() -> HTTPException:
    """Build a consistent profile-not-found response."""

    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Player profile not found.",
    )


def serialize_profile(
    profile: UserProfile,
) -> PlayerProfileResponse:
    """
    Convert an ORM profile into a validated API response.

    Only fields defined in PlayerProfileResponse
    are exposed to the client.
    """

    return PlayerProfileResponse.model_validate(
        profile
    )


# ============================================================
# Create Profile
# ============================================================

@router.post(
    "/me",
    response_model=PlayerProfileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create my chess profile",
    responses={
        401: {
            "description": "Authentication required.",
        },
        409: {
            "description": "Profile already exists.",
        },
    },
)
async def create_my_profile(
    payload: PlayerProfileCreate,
    current_user: CurrentUser,
    session: DBSession,
) -> PlayerProfileResponse:
    """
    Create a profile for the authenticated user.

    The profile ID comes from Supabase Auth.

    PostgreSQL ON CONFLICT DO NOTHING prevents
    duplicate inserts during concurrent requests.

    The authenticated user must already exist in
    Supabase auth.users.
    """

    values = {
        "id": current_user.id,
        "display_name": payload.display_name,
        "chesscom_username": payload.chesscom_username,
        "training_preferences": (
            payload.training_preferences.model_dump()
        ),
    }

    statement = (
        insert(UserProfile)
        .values(**values)
        .on_conflict_do_nothing(
            index_elements=["id"]
        )
        .returning(UserProfile.id)
    )

    result = await session.execute(statement)

    inserted_id = result.scalar_one_or_none()

    if inserted_id is None:
        await session.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Player profile already exists.",
        )

    await session.commit()

    profile = await find_own_profile(
        session=session,
        user_id=current_user.id,
    )

    if profile is None:
        logger.error(
            "Created profile could not be retrieved."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to load created profile.",
        )

    return serialize_profile(profile)


# ============================================================
# Retrieve Profile
# ============================================================

@router.get(
    "/me",
    response_model=PlayerProfileResponse,
    summary="Get my chess profile",
    responses={
        401: {
            "description": "Authentication required.",
        },
        404: {
            "description": "Profile not found.",
        },
    },
)
async def get_my_profile(
    current_user: CurrentUser,
    session: DBSession,
) -> PlayerProfileResponse:
    """
    Retrieve the current authenticated player's profile.

    No user ID is accepted from query parameters.
    """

    profile = await find_own_profile(
        session=session,
        user_id=current_user.id,
    )

    if profile is None:
        raise profile_not_found()

    return serialize_profile(profile)


# ============================================================
# Update Profile
# ============================================================

@router.patch(
    "/me",
    response_model=PlayerProfileResponse,
    summary="Update my chess profile",
    responses={
        401: {
            "description": "Authentication required.",
        },
        404: {
            "description": "Profile not found.",
        },
    },
)
async def update_my_profile(
    payload: PlayerProfileUpdate,
    current_user: CurrentUser,
    session: DBSession,
) -> PlayerProfileResponse:
    """
    Update permitted profile fields.

    Only explicitly supplied fields are modified.

    The authenticated user cannot modify:
    - Profile ID
    - Profile ownership
    - Authentication role
    - Creation timestamp
    - Update timestamp directly

    Training preferences are validated by Pydantic.
    """

    profile = await find_own_profile(
        session=session,
        user_id=current_user.id,
    )

    if profile is None:
        raise profile_not_found()

    changes = payload.model_dump(
        exclude_unset=True,
    )

    # Normalize the preferences field to a JSON-
    # serializable dictionary before persistence.
    if "training_preferences" in changes:
        preferences = payload.training_preferences

        # Pydantic rejects explicit null preferences.
        # This guard keeps persistence defensive.
        if preferences is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Training preferences cannot be null."
                ),
            )

        changes["training_preferences"] = (
            preferences.model_dump()
        )

    # An empty request must not generate a database write.
    if not changes:
        return serialize_profile(profile)

    for field_name, value in changes.items():
        setattr(
            profile,
            field_name,
            value,
        )

    await session.commit()
    await session.refresh(profile)

    return serialize_profile(profile)


# ============================================================
# End of Player Profile Endpoints
# ============================================================
