
"""
ChessDNA AI — Player Profile Schemas
====================================

Pydantic v2 schemas for authenticated player profiles.

Includes:
- Validated display names
- Chess.com username validation
- Structured training preferences
- Profile creation
- Partial profile updates
- Safe API response serialization

Security:
    User IDs are never accepted from client input.
    Profile ownership is determined by verified JWTs.
    Unknown request fields are rejected.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


# ============================================================
# Shared Schema Configuration
# ============================================================

class StrictSchema(BaseModel):
    """Base schema that rejects unexpected fields."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


# ============================================================
# Training Preferences
# ============================================================

class TrainingPreferences(StrictSchema):
    """
    Personalized chess training preferences.

    These are user-selected settings, not inferred
    chess weaknesses or AI-generated evaluations.
    """

    preferred_time_control: Literal[
        "bullet",
        "blitz",
        "rapid",
        "classical",
        "daily",
    ] = "rapid"

    difficulty: Literal[
        "beginner",
        "intermediate",
        "advanced",
        "adaptive",
    ] = "adaptive"

    daily_puzzle_goal: int = Field(
        default=10,
        ge=1,
        le=100,
        description=(
            "Target number of puzzles per training day."
        ),
    )

    training_focus: Literal[
        "balanced",
        "tactics",
        "openings",
        "middlegames",
        "endgames",
    ] = "balanced"

    preferred_coach_style: Literal[
        "concise",
        "detailed",
        "socratic",
    ] = "detailed"


# ============================================================
# Shared Player Input
# ============================================================

class PlayerFields(StrictSchema):
    """
    User-controlled profile attributes.

    Values are validated before being stored.
    """

    display_name: str | None = Field(
        default=None,
        max_length=80,
    )

    chesscom_username: str | None = Field(
        default=None,
        max_length=100,
    )

    @field_validator("display_name")
    @classmethod
    def normalize_display_name(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = " ".join(value.split())

        if not value:
            return None

        if len(value) > 80:
            raise ValueError(
                "Display name must not exceed 80 characters."
            )

        if any(
            ord(character) < 32
            for character in value
        ):
            raise ValueError(
                "Display name contains invalid characters."
            )

        return value

    @field_validator("chesscom_username")
    @classmethod
    def validate_chesscom_username(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = value.strip()

        if not value:
            return None

        # Basic username-format validation.
        # This does not establish Chess.com ownership.
        if not re.fullmatch(
            r"[A-Za-z0-9_-]{3,25}",
            value,
        ):
            raise ValueError(
                "Chess.com username must contain "
                "3–25 letters, numbers, underscores, "
                "or hyphens."
            )

        return value


# ============================================================
# Profile Creation
# ============================================================

class PlayerProfileCreate(PlayerFields):
    """
    Initial authenticated profile information.

    The profile ID always comes from Supabase Auth.
    """

    training_preferences: TrainingPreferences = Field(
        default_factory=TrainingPreferences,
    )


# ============================================================
# Profile Update
# ============================================================

class PlayerProfileUpdate(PlayerFields):
    """
    Partial update for an existing profile.

    Fields omitted from the JSON request will remain
    unchanged.

    Explicit null is permitted for display_name and
    chesscom_username, allowing users to clear them.

    Training preferences, when supplied, replace the
    previous preference configuration.
    """

    training_preferences: TrainingPreferences | None = None

    @field_validator("training_preferences")
    @classmethod
    def prevent_null_preferences(
        cls,
        value: TrainingPreferences | None,
    ) -> TrainingPreferences:
        if value is None:
            raise ValueError(
                "Training preferences cannot be null."
            )

        return value


# ============================================================
# Profile API Response
# ============================================================

class PlayerProfileResponse(StrictSchema):
    """
    Public API representation of the authenticated
    user's own chess profile.

    Does not expose authentication secrets,
    database credentials, or unrelated player data.
    """

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
    )

    id: UUID

    display_name: str | None

    chesscom_username: str | None

    training_preferences: TrainingPreferences

    created_at: datetime

    updated_at: datetime


# ============================================================
# End of Player Profile Schemas
# ============================================================
