
"""
ChessDNA AI — Authentication Security
=====================================

Verifies Supabase Auth access tokens.

Security guarantees:
- No unsigned JWTs
- Only explicitly allowed signing algorithms
- Signature verification using trusted JWKS
- Issuer verification
- Audience verification
- Expiration verification
- Required claims validation
- UUID subject validation
- Authenticated role enforcement

This module supports Supabase projects configured
with asymmetric JWT signing keys (ES256 or RS256).

Legacy symmetric HS256 JWT secrets are intentionally
not supported. They must not be exposed or used as
a shortcut for token validation.

No database access occurs in this module.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import jwt
from jwt import (
    InvalidTokenError,
    PyJWKClient,
    PyJWKClientError,
)
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings


# ============================================================
# Constants
# ============================================================

ALLOWED_JWT_ALGORITHMS = frozenset({
    "ES256",
    "RS256",
})

CLOCK_SKEW_SECONDS = 30

JWKS_CACHE_SECONDS = 300


# ============================================================
# Authentication Errors
# ============================================================

class AuthenticationError(Exception):
    """
    An authentication token is invalid or unacceptable.

    Error messages are deliberately generic.
    """

    def __init__(
        self,
        message: str = "Invalid authentication token.",
    ) -> None:
        super().__init__(message)


class AuthenticationConfigurationError(RuntimeError):
    """
    Required authentication configuration is unavailable.
    """


# ============================================================
# Authenticated User Schema
# ============================================================

class AuthenticatedUser(BaseModel):
    """
    Verified identity of a Supabase user.

    The user ID comes from the verified JWT subject.

    It must never be taken from an untrusted request
    body, query parameter, or client-supplied header.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    id: UUID

    role: str = Field(
        min_length=1,
    )

    audience: str

    issuer: str


# ============================================================
# Supabase URL Validation
# ============================================================

def get_authentication_urls(
    settings: Settings,
) -> tuple[str, str]:
    """
    Return the trusted Supabase issuer and JWKS URLs.

    Supabase JWT issuer:
        https://PROJECT.supabase.co/auth/v1

    Default JWKS endpoint:
        https://PROJECT.supabase.co/auth/v1/.well-known/jwks.json

    A configured JWKS override is allowed for projects
    using a custom Supabase Auth domain.
    """

    if not settings.supabase_url:
        raise AuthenticationConfigurationError(
            "CHESSDNA_SUPABASE_URL is not configured."
        )

    base_url = settings.supabase_url.rstrip("/")

    parsed = urlsplit(base_url)

    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise AuthenticationConfigurationError(
            "Supabase URL must be a valid HTTPS origin."
        )

    issuer = f"{base_url}/auth/v1"

    jwks_url = (
        settings.supabase_jwks_url
        or f"{issuer}/.well-known/jwks.json"
    )

    jwks_parsed = urlsplit(jwks_url)

    if (
        jwks_parsed.scheme != "https"
        or not jwks_parsed.hostname
        or jwks_parsed.username
        or jwks_parsed.password
        or jwks_parsed.fragment
    ):
        raise AuthenticationConfigurationError(
            "JWKS URL must be a valid HTTPS URL."
        )

    return issuer, jwks_url


# ============================================================
# JWKS Client Cache
# ============================================================

@lru_cache(maxsize=8)
def get_jwks_client(
    jwks_url: str,
) -> PyJWKClient:
    """
    Reuse the JWKS client for a trusted endpoint.

    PyJWT provides key-set caching and refreshes signing
    keys when an unknown key ID is encountered.

    Network requests will run in a worker thread to
    avoid blocking FastAPI's asynchronous event loop.
    """

    return PyJWKClient(
        uri=jwks_url,
        cache_jwk_set=True,
        lifespan=JWKS_CACHE_SECONDS,
        cache_keys=False,
        timeout=5,
    )


# ============================================================
# Token Verification
# ============================================================

def verify_access_token_sync(
    token: str,
    settings: Settings,
) -> AuthenticatedUser:
    """
    Verify an access token synchronously.

    Signature verification uses Supabase's trusted JWKS.

    This function may perform network I/O and should
    be invoked using asyncio.to_thread() from async
    request handlers.
    """

    issuer, jwks_url = get_authentication_urls(
        settings
    )

    if not token or len(token) > 16384:
        raise AuthenticationError()

    try:
        # The header is inspected ONLY to reject
        # unsupported algorithms before key retrieval.
        # It is not trusted for authorization.

        header = jwt.get_unverified_header(token)

        algorithm = header.get("alg")

        if algorithm not in ALLOWED_JWT_ALGORITHMS:
            raise AuthenticationError()

        if not header.get("kid"):
            raise AuthenticationError()

        client = get_jwks_client(jwks_url)

        signing_key = (
            client.get_signing_key_from_jwt(token)
        )

        claims: dict[str, Any] = jwt.decode(
            jwt=token,
            key=signing_key.key,
            algorithms=[algorithm],
            audience=settings.supabase_jwt_audience,
            issuer=issuer,
            leeway=CLOCK_SKEW_SECONDS,
            options={
                "verify_signature": True,
                "verify_aud": True,
                "verify_iss": True,
                "verify_exp": True,
                "verify_iat": True,
                "require": [
                    "sub",
                    "iss",
                    "aud",
                    "exp",
                    "iat",
                ],
            },
        )

        # Supabase Auth access tokens issued for signed-in
        # users should have the authenticated role.
        # Do not accept anon or service_role tokens here.

        role = claims.get("role")

        if role != "authenticated":
            raise AuthenticationError()

        subject = claims.get("sub")

        if not isinstance(subject, str):
            raise AuthenticationError()

        try:
            user_id = UUID(subject)
        except (ValueError, TypeError) as exc:
            raise AuthenticationError() from exc

        audience = claims.get("aud")

        if isinstance(audience, list):
            if settings.supabase_jwt_audience not in audience:
                raise AuthenticationError()

            normalized_audience = (
                settings.supabase_jwt_audience
            )

        elif isinstance(audience, str):
            normalized_audience = audience

        else:
            raise AuthenticationError()

        return AuthenticatedUser(
            id=user_id,
            role=role,
            audience=normalized_audience,
            issuer=issuer,
        )

    except AuthenticationError:
        raise

    except (
        InvalidTokenError,
        PyJWKClientError,
        ValueError,
        TypeError,
        KeyError,
    ) as exc:
        raise AuthenticationError() from exc


async def verify_access_token(
    token: str,
    settings: Settings,
) -> AuthenticatedUser:
    """
    Asynchronous interface for token verification.

    JWKS retrieval uses blocking HTTP internally,
    so verification is delegated to a worker thread.
    """

    return await asyncio.to_thread(
        verify_access_token_sync,
        token,
        settings,
    )


# ============================================================
# End of security module
# ============================================================
