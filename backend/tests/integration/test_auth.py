
"""
ChessDNA AI — Authentication Security Tests
===========================================

Tests Supabase-style JWT verification using locally
generated ES256 cryptographic keys.

Coverage:
- Valid JWT signature and authenticated identity
- Asynchronous verification
- Expired tokens
- Invalid signatures
- Incorrect issuer and audience
- Unauthorized role
- Invalid user UUID
- Missing required claims
- Future-issued tokens
- Unsupported HS256 tokens
- Missing signing key ID
- Malformed and oversized tokens
- Protected HTTP endpoints
- Missing authentication configuration

No real Supabase requests or database writes occur.

JWKS key retrieval is mocked, but PyJWT performs
real cryptographic signature validation.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import jwt
import pytest

from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.security import (
    AuthenticationError,
    AuthenticatedUser,
    verify_access_token,
    verify_access_token_sync,
)
from app.db.models import UserProfile
from app.db.session import get_db_session
from app.main import create_app
from app.schemas.player import TrainingPreferences


# ============================================================
# Test Constants
# ============================================================

TEST_USER_ID = UUID(
    "11111111-1111-4111-8111-111111111111"
)

SUPABASE_URL = "https://test-project.supabase.co"

EXPECTED_ISSUER = f"{SUPABASE_URL}/auth/v1"

PROFILE_ENDPOINT = "/api/v1/players/me"

TEST_KEY_ID = "local-test-key"


# ============================================================
# Configuration Fixture
# ============================================================

@pytest.fixture
def settings() -> Settings:
    """Build isolated authentication settings."""

    return Settings(
        _env_file=None,
        environment="test",
        debug=False,
        database_url=None,
        supabase_url=SUPABASE_URL,
        supabase_jwks_url=None,
        supabase_jwt_audience="authenticated",
        cors_origins="http://localhost:5173",
        log_level="WARNING",
    )


# ============================================================
# Cryptographic Fixtures
# ============================================================

@pytest.fixture
def private_key():
    """
    Generate an ephemeral EC P-256 signing key.

    The private key exists only in test memory.
    """

    return ec.generate_private_key(
        ec.SECP256R1()
    )


@pytest.fixture
def trusted_jwks(
    monkeypatch: pytest.MonkeyPatch,
    private_key,
):
    """
    Replace external JWKS key retrieval.

    Return the locally generated public key to the
    application's normal JWT verification function.

    Cryptographic verification remains enabled.
    """

    public_key = private_key.public_key()

    def fake_jwks_client(_url: str):
        return SimpleNamespace(
            get_signing_key_from_jwt=lambda _token: (
                SimpleNamespace(key=public_key)
            )
        )

    monkeypatch.setattr(
        "app.core.security.get_jwks_client",
        fake_jwks_client,
    )

    return private_key


# ============================================================
# JWT Factory
# ============================================================

def create_test_token(
    private_key,
    *,
    overrides: dict[str, Any] | None = None,
    remove: tuple[str, ...] = (),
    include_kid: bool = True,
) -> str:
    """
    Create a cryptographically signed test token.

    By default, the token represents a valid
    authenticated Supabase-style user.

    Individual tests may override or remove claims.
    """

    now = datetime.now(timezone.utc)

    claims: dict[str, Any] = {
        "sub": str(TEST_USER_ID),
        "iss": EXPECTED_ISSUER,
        "aud": "authenticated",
        "role": "authenticated",
        "iat": now,
        "exp": now + timedelta(hours=1),
    }

    if overrides:
        claims.update(overrides)

    for claim in remove:
        claims.pop(claim, None)

    headers = (
        {"kid": TEST_KEY_ID}
        if include_kid
        else {}
    )

    return jwt.encode(
        payload=claims,
        key=private_key,
        algorithm="ES256",
        headers=headers,
    )


# ============================================================
# Valid Token Tests
# ============================================================

def test_valid_jwt_returns_authenticated_user(
    settings: Settings,
    trusted_jwks,
) -> None:
    """A correctly signed JWT returns verified identity."""

    token = create_test_token(trusted_jwks)

    user = verify_access_token_sync(
        token,
        settings,
    )

    assert isinstance(user, AuthenticatedUser)

    assert user.id == TEST_USER_ID
    assert user.role == "authenticated"
    assert user.audience == "authenticated"
    assert user.issuer == EXPECTED_ISSUER


@pytest.mark.asyncio
async def test_async_token_verification(
    settings: Settings,
    trusted_jwks,
) -> None:
    """The async verification interface must work."""

    token = create_test_token(trusted_jwks)

    user = await verify_access_token(
        token,
        settings,
    )

    assert user.id == TEST_USER_ID


# ============================================================
# Claim Validation Tests
# ============================================================

@pytest.mark.parametrize(
    "overrides",
    [
        {
            "iss": "https://another-project.supabase.co/auth/v1",
        },
        {
            "aud": "different-audience",
        },
        {
            "role": "anon",
        },
        {
            "role": "service_role",
        },
        {
            "sub": "not-a-valid-uuid",
        },
    ],
    ids=[
        "incorrect-issuer",
        "incorrect-audience",
        "anonymous-role",
        "service-role",
        "invalid-user-id",
    ],
)
def test_invalid_claims_are_rejected(
    settings: Settings,
    trusted_jwks,
    overrides: dict[str, Any],
) -> None:
    """Invalid identity claims must fail verification."""

    token = create_test_token(
        trusted_jwks,
        overrides=overrides,
    )

    with pytest.raises(AuthenticationError):
        verify_access_token_sync(
            token,
            settings,
        )


@pytest.mark.parametrize(
    "missing_claim",
    [
        "sub",
        "iss",
        "aud",
        "exp",
        "iat",
    ],
)
def test_required_claims_cannot_be_missing(
    settings: Settings,
    trusted_jwks,
    missing_claim: str,
) -> None:
    """Every required JWT claim must be present."""

    token = create_test_token(
        trusted_jwks,
        remove=(missing_claim,),
    )

    with pytest.raises(AuthenticationError):
        verify_access_token_sync(
            token,
            settings,
        )


# ============================================================
# Expiration and Timing
# ============================================================

def test_expired_token_is_rejected(
    settings: Settings,
    trusted_jwks,
) -> None:
    """Expired access tokens cannot authenticate."""

    now = datetime.now(timezone.utc)

    token = create_test_token(
        trusted_jwks,
        overrides={
            "iat": now - timedelta(hours=2),
            "exp": now - timedelta(hours=1),
        },
    )

    with pytest.raises(AuthenticationError):
        verify_access_token_sync(
            token,
            settings,
        )


def test_future_issued_token_is_rejected(
    settings: Settings,
    trusted_jwks,
) -> None:
    """Tokens issued far in the future are invalid."""

    now = datetime.now(timezone.utc)

    token = create_test_token(
        trusted_jwks,
        overrides={
            "iat": now + timedelta(hours=1),
        },
    )

    with pytest.raises(AuthenticationError):
        verify_access_token_sync(
            token,
            settings,
        )


# ============================================================
# Signature Security
# ============================================================

def test_wrong_signing_key_is_rejected(
    settings: Settings,
    trusted_jwks,
) -> None:
    """
    A token signed with an untrusted key must fail.

    The fake JWKS continues returning the original
    trusted public key.
    """

    attacker_key = ec.generate_private_key(
        ec.SECP256R1()
    )

    token = create_test_token(attacker_key)

    with pytest.raises(AuthenticationError):
        verify_access_token_sync(
            token,
            settings,
        )


def test_hs256_algorithm_is_rejected(
    settings: Settings,
    trusted_jwks,
) -> None:
    """
    Reject algorithms outside the configured allowlist.

    This includes symmetric HS256 tokens.
    """

    now = datetime.now(timezone.utc)

    token = jwt.encode(
        {
            "sub": str(TEST_USER_ID),
            "iss": EXPECTED_ISSUER,
            "aud": "authenticated",
            "role": "authenticated",
            "iat": now,
            "exp": now + timedelta(hours=1),
        },
        key="local-test-secret",
        algorithm="HS256",
        headers={"kid": TEST_KEY_ID},
    )

    with pytest.raises(AuthenticationError):
        verify_access_token_sync(
            token,
            settings,
        )


def test_missing_key_id_is_rejected(
    settings: Settings,
    trusted_jwks,
) -> None:
    """JWTs without a key identifier must be rejected."""

    token = create_test_token(
        trusted_jwks,
        include_kid=False,
    )

    with pytest.raises(AuthenticationError):
        verify_access_token_sync(
            token,
            settings,
        )


@pytest.mark.parametrize(
    "token",
    [
        "",
        "not-a-jwt",
        "a.b.c",
        "x" * 20000,
    ],
)
def test_malformed_tokens_are_rejected(
    settings: Settings,
    trusted_jwks,
    token: str,
) -> None:
    """Malformed and oversized tokens must fail safely."""

    with pytest.raises(AuthenticationError):
        verify_access_token_sync(
            token,
            settings,
        )


# ============================================================
# Protected HTTP Endpoint Tests
# ============================================================

def build_test_app(settings: Settings) -> FastAPI:
    """Create an isolated FastAPI application."""

    return create_app(settings)


async def request_profile(
    application: FastAPI,
    token: str | None,
):
    """Send a profile request without external networking."""

    headers = {}

    if token is not None:
        headers["Authorization"] = f"Bearer {token}"

    transport = ASGITransport(
        app=application,
        raise_app_exceptions=False,
    )

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.get(
            PROFILE_ENDPOINT,
            headers=headers,
        )


@pytest.mark.asyncio
async def test_valid_signed_token_accesses_profile(
    settings: Settings,
    trusted_jwks,
) -> None:
    """
    Verify the complete HTTP authentication dependency.

    The JWT is validated cryptographically.

    Only the database dependency is replaced.
    """

    application = build_test_app(settings)

    session = AsyncMock(spec=AsyncSession)

    now = datetime.now(timezone.utc)

    profile = UserProfile(
        id=TEST_USER_ID,
        display_name="Verified Player",
        chesscom_username="test_player",
        training_preferences=(
            TrainingPreferences().model_dump()
        ),
        created_at=now,
        updated_at=now,
    )

    result = MagicMock()
    result.scalar_one_or_none.return_value = profile

    session.execute.return_value = result

    async def override_db_session():
        yield session

    application.dependency_overrides[
        get_db_session
    ] = override_db_session

    token = create_test_token(trusted_jwks)

    response = await request_profile(
        application,
        token,
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["id"] == str(TEST_USER_ID)
    assert payload["display_name"] == "Verified Player"

    session.execute.assert_awaited_once()

    # Confirm SQL is scoped to the verified user ID.
    statement = session.execute.await_args.args[0]

    assert TEST_USER_ID in (
        statement.compile().params.values()
    )


@pytest.mark.asyncio
async def test_missing_token_returns_401(
    settings: Settings,
) -> None:
    """Anonymous users cannot access private profiles."""

    application = build_test_app(settings)

    response = await request_profile(
        application,
        None,
    )

    assert response.status_code == 401

    assert response.headers["www-authenticate"] == (
        "Bearer"
    )


@pytest.mark.asyncio
async def test_invalid_signed_token_returns_401(
    settings: Settings,
    trusted_jwks,
) -> None:
    """Invalid signatures must be rejected at HTTP level."""

    application = build_test_app(settings)

    attacker_key = ec.generate_private_key(
        ec.SECP256R1()
    )

    token = create_test_token(attacker_key)

    response = await request_profile(
        application,
        token,
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_missing_auth_configuration_returns_503(
    settings: Settings,
    trusted_jwks,
) -> None:
    """
    Missing trusted issuer configuration must fail closed.

    Authentication must not be bypassed when Supabase
    settings are missing.
    """

    unconfigured_settings = settings.model_copy(
        update={
            "supabase_url": None,
        }
    )

    application = build_test_app(
        unconfigured_settings
    )

    token = create_test_token(trusted_jwks)

    response = await request_profile(
        application,
        token,
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Authentication service unavailable."
    )


# ============================================================
# End of Authentication Security Tests
# ============================================================
