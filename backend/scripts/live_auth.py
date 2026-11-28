
"""
ChessDNA AI — Live Supabase Authentication Check
================================================

Verifies real Supabase Auth integration.

- Signs in an existing test user
- Uses the public Supabase API key
- Validates the access token using trusted JWKS
- Checks issuer, audience, signature and identity
- Never prints passwords, access tokens or refresh tokens
- Never writes to the application database

Run from backend:
    python -m scripts.live_auth
"""

from __future__ import annotations

import asyncio
import getpass
import sys
from dataclasses import dataclass
from uuid import UUID

import httpx

from app.core.config import Settings, get_settings
from app.core.security import (
    AuthenticationConfigurationError,
    AuthenticationError,
    verify_access_token,
    get_authentication_urls,
)


class LiveAuthError(RuntimeError):
    """A safe-to-display authentication check failure."""


@dataclass(frozen=True, repr=False)
class LiveSession:
    """Verified test session. Never log this object."""

    access_token: str
    user_id: UUID


async def authenticate(
    settings: Settings,
) -> LiveSession:
    """
    Authenticate using a real Supabase Auth account.

    Credentials are entered interactively, not stored
    in code, environment variables or command history.
    """

    if not settings.supabase_anon_key:
        raise LiveAuthError(
            "CHESSDNA_SUPABASE_ANON_KEY is missing. "
            "Configure the publishable API key in .env."
        )

    if not settings.supabase_url:
        raise LiveAuthError(
            "CHESSDNA_SUPABASE_URL is missing."
        )

    # Also validates the configured Supabase origin.
    issuer, _ = get_authentication_urls(settings)

    api_key = (
        settings.supabase_anon_key.get_secret_value()
    )

    if not api_key.strip():
        raise LiveAuthError(
            "The Supabase publishable key is empty."
        )

    print("\nChessDNA AI — Supabase Test Login")
    print("Credentials will not be saved or displayed.")

    email = input("Test user email: ").strip()
    password = getpass.getpass(
        "Test user password: "
    )

    if not email or not password:
        raise LiveAuthError(
            "Both email and password are required."
        )

    endpoint = f"{issuer}/token"

    try:
        async with httpx.AsyncClient(
            timeout=20.0,
            follow_redirects=False,
        ) as client:
            response = await client.post(
                endpoint,
                params={
                    "grant_type": "password",
                },
                headers={
                    "apikey": api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json={
                    "email": email,
                    "password": password,
                },
            )

    except httpx.HTTPError as exc:
        raise LiveAuthError(
            "Could not reach Supabase Auth: "
            f"{type(exc).__name__}."
        ) from None

    finally:
        # Do not retain the input variable longer than
        # necessary. Python does not guarantee memory
        # erasure, but credentials are never logged.
        password = None

    if response.status_code in (400, 401, 422):
        raise LiveAuthError(
            "Supabase rejected the login. Check the "
            "test user's credentials and email confirmation."
        )

    if response.status_code == 429:
        raise LiveAuthError(
            "Supabase rate limit reached. "
            "Try again later."
        )

    if response.status_code != 200:
        raise LiveAuthError(
            "Supabase login failed with HTTP "
            f"{response.status_code}."
        )

    try:
        payload = response.json()
        token = payload["access_token"]

        if not isinstance(token, str) or not token:
            raise ValueError("Missing access token")

    except (ValueError, KeyError, TypeError):
        raise LiveAuthError(
            "Supabase returned an invalid session response."
        ) from None

    try:
        identity = await verify_access_token(
            token,
            settings,
        )

    except (
        AuthenticationError,
        AuthenticationConfigurationError,
    ) as exc:
        raise LiveAuthError(
            "Token validation failed. Confirm that "
            "Supabase uses an asymmetric JWT signing "
            "key supported by our backend."
        ) from None

    except Exception as exc:
        raise LiveAuthError(
            "Token verification service unavailable: "
            f"{type(exc).__name__}."
        ) from None

    return LiveSession(
        access_token=token,
        user_id=identity.id,
    )


async def main() -> None:
    settings = get_settings()
    session = await authenticate(settings)

    print("\n[PASS] Supabase login successful.")
    print("[PASS] JWT signature and claims verified.")
    print("[PASS] Authenticated user UUID validated.")
    print(
        "Verified user ID suffix:",
        str(session.user_id)[-8:],
    )
    print("\nNo application database records were changed.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (
        LiveAuthError,
        AuthenticationConfigurationError,
    ) as exc:
        print(f"\n[FAIL] {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nAuthentication check cancelled.")
        sys.exit(130)
