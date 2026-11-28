
"""
ChessDNA AI — FastAPI Dependencies
=================================

Reusable request dependencies.

Responsibilities:
- Extract Bearer authentication tokens
- Verify Supabase access tokens
- Return a trusted authenticated user
- Reject unauthorized requests
- Avoid exposing authentication internals

Future protected endpoints will use:

    current_user: CurrentUser

This module does not implement an authentication
endpoint. Supabase Auth handles sign-in and token
issuance.

FastAPI verifies the token on each protected request.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import (
    Depends,
    HTTPException,
    Request,
    status,
)

from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from app.core.config import Settings
from app.core.security import (
    AuthenticatedUser,
    AuthenticationConfigurationError,
    AuthenticationError,
    verify_access_token,
)


# ============================================================
# Logger
# ============================================================

logger = logging.getLogger(
    "chessdna.auth"
)


# ============================================================
# Security Scheme
# ============================================================

bearer_scheme = HTTPBearer(
    scheme_name="SupabaseAccessToken",
    description=(
        "A valid Supabase Auth access token. "
        "Provide the token without the Bearer prefix "
        "in Swagger's authorization dialog."
    ),
    auto_error=False,
)


# ============================================================
# HTTP Error Helpers
# ============================================================

def unauthorized_error() -> HTTPException:
    """
    Return a generic HTTP 401 response.

    Do not reveal whether a token is:
    - Expired
    - Malformed
    - Incorrectly signed
    - Issued for another project
    """

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required or token invalid.",
        headers={
            "WWW-Authenticate": "Bearer",
            "Cache-Control": "no-store",
        },
    )


def auth_unavailable_error() -> HTTPException:
    """
    Authentication cannot be performed safely.
    """

    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Authentication service unavailable.",
        headers={
            "Cache-Control": "no-store",
        },
    )


# ============================================================
# Settings Dependency
# ============================================================

def get_request_settings(
    request: Request,
) -> Settings:
    """
    Return settings belonging to the current FastAPI app.

    This supports isolated test applications with
    explicitly supplied configuration.
    """

    settings = getattr(
        request.app.state,
        "settings",
        None,
    )

    if not isinstance(settings, Settings):
        raise auth_unavailable_error()

    return settings


# ============================================================
# Authenticated User Dependency
# ============================================================

async def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
    settings: Annotated[
        Settings,
        Depends(get_request_settings),
    ],
) -> AuthenticatedUser:
    """
    Verify the caller's identity.

    Expected request header:

        Authorization: Bearer <supabase_access_token>

    Returns:
        AuthenticatedUser containing a verified UUID.

    Raises:
        HTTP 401 for missing or invalid credentials.
        HTTP 503 for unavailable auth configuration
        or verification infrastructure.

    Does NOT trust:
        - User IDs from request bodies
        - User IDs from query parameters
        - Unverified JWT claims
    """

    if credentials is None:
        raise unauthorized_error()

    if credentials.scheme.lower() != "bearer":
        raise unauthorized_error()

    token = credentials.credentials

    if not token:
        raise unauthorized_error()

    try:
        user = await verify_access_token(
            token=token,
            settings=settings,
        )

        return user

    except AuthenticationConfigurationError:
        logger.error(
            "Supabase authentication configuration "
            "is missing or invalid."
        )

        raise auth_unavailable_error() from None

    except AuthenticationError:
        raise unauthorized_error() from None

    except Exception as exc:
        # Network errors from JWKS retrieval can include
        # infrastructure details. Log only the type here.
        logger.warning(
            "Authentication verification unavailable | "
            "error_type=%s",
            type(exc).__name__,
        )

        raise auth_unavailable_error() from None


# ============================================================
# Reusable Type Alias
# ============================================================

CurrentUser = Annotated[
    AuthenticatedUser,
    Depends(get_current_user),
]


# ============================================================
# Example for future API endpoints
# ============================================================

# from app.api.dependencies import CurrentUser
#
# @router.get("/me")
# async def get_my_profile(
#     current_user: CurrentUser,
# ):
#     return {
#         "user_id": str(current_user.id)
#     }
#
# The actual profile endpoint will be implemented
# later with database ownership enforcement.


# ============================================================
# End of dependencies
# ============================================================
