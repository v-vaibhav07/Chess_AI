
"""
ChessDNA AI — Live Player Profile Verification
==============================================

End-to-end verification:

Supabase Auth
    -> Signed access token
    -> FastAPI JWT verification
    -> SQLAlchemy PostgreSQL
    -> Supabase profile table

Default behavior is READ-ONLY.

Options:
    --create   Create a missing test profile
    --patch    Temporarily update and restore its name

All writes require interactive confirmation.

Run:
    python -m scripts.live_profile_check
    python -m scripts.live_profile_check --create
    python -m scripts.live_profile_check --patch

Never prints access tokens or passwords.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any
from urllib.parse import urlsplit

import httpx

from app.core.config import get_settings

from scripts.live_auth import (
    LiveAuthError,
    LiveSession,
    authenticate,
)


API_PATH = "/api/v1/players/me"


class ProfileCheckError(RuntimeError):
    """Safe-to-display profile verification failure."""


def validate_local_url(url: str) -> str:
    """
    Restrict the development probe to local FastAPI.

    This prevents accidentally sending a live
    access token to an untrusted remote endpoint.
    """

    parsed = urlsplit(url)

    if (
        parsed.scheme != "http"
        or parsed.hostname not in (
            "127.0.0.1",
            "localhost",
        )
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ProfileCheckError(
            "Only a local HTTP FastAPI URL is supported."
        )

    return url.rstrip("/")


async def send_request(
    client: httpx.AsyncClient,
    method: str,
    payload: dict[str, Any] | None = None,
) -> httpx.Response:
    """Make one request without exposing auth headers."""

    try:
        return await client.request(
            method,
            API_PATH,
            json=payload,
        )

    except httpx.HTTPError as exc:
        raise ProfileCheckError(
            "FastAPI request failed: "
            f"{type(exc).__name__}."
        ) from None


def parse_profile(
    response: httpx.Response,
    session: LiveSession,
) -> dict[str, Any]:
    """
    Validate an HTTP 200/201 profile response.

    Confirm that FastAPI returns the identity
    belonging to the authenticated test user.
    """

    if response.status_code not in (200, 201):
        raise ProfileCheckError(
            "Profile request returned HTTP "
            f"{response.status_code}."
        )

    try:
        profile = response.json()

        if not isinstance(profile, dict):
            raise ValueError("Invalid profile")

        if profile.get("id") != str(session.user_id):
            raise ValueError("Profile identity mismatch")

    except (ValueError, TypeError):
        raise ProfileCheckError(
            "Invalid profile response or identity mismatch."
        ) from None

    return profile


async def get_profile(
    client: httpx.AsyncClient,
    session: LiveSession,
) -> dict[str, Any] | None:
    """Fetch the authenticated user's profile."""

    response = await send_request(client, "GET")

    if response.status_code == 404:
        return None

    return parse_profile(response, session)


async def create_profile(
    client: httpx.AsyncClient,
    session: LiveSession,
) -> dict[str, Any]:
    """Create one explicitly authorized test profile."""

    print(
        "\nThis will CREATE a real profile "
        "in your Supabase database."
    )

    confirmation = input(
        "Type CREATE to continue: "
    ).strip()

    if confirmation != "CREATE":
        raise ProfileCheckError(
            "Profile creation was cancelled."
        )

    response = await send_request(
        client,
        "POST",
        {
            "display_name": "ChessDNA Test Player",
            "training_preferences": {
                "difficulty": "adaptive",
                "training_focus": "balanced",
                "daily_puzzle_goal": 10,
            },
        },
    )

    return parse_profile(response, session)


async def test_profile_update(
    client: httpx.AsyncClient,
    session: LiveSession,
    profile: dict[str, Any],
) -> None:
    """
    Temporarily modify the display name, verify it,
    and restore the original value.

    An unsuccessful restoration is reported clearly.
    """

    original_name = profile.get("display_name")

    temporary_name = "ChessDNA Smoke Test"

    if original_name == temporary_name:
        temporary_name = "ChessDNA Verified Test"

    print(
        "\nThis will TEMPORARILY update your profile "
        "and then restore its original display name."
    )

    confirmation = input(
        "Type PATCH to continue: "
    ).strip()

    if confirmation != "PATCH":
        print("Profile update skipped.")
        return

    changed = False

    try:
        response = await send_request(
            client,
            "PATCH",
            {"display_name": temporary_name},
        )

        updated = parse_profile(response, session)
        changed = True

        if updated.get("display_name") != temporary_name:
            raise ProfileCheckError(
                "PATCH did not return the expected name."
            )

        fetched = await get_profile(client, session)

        if (
            fetched is None
            or fetched.get("display_name")
            != temporary_name
        ):
            raise ProfileCheckError(
                "Updated profile was not persisted."
            )

        print("[PASS] Profile PATCH persisted.")

    finally:
        if changed:
            try:
                restore_response = await send_request(
                    client,
                    "PATCH",
                    {"display_name": original_name},
                )

                restored = parse_profile(
                    restore_response,
                    session,
                )

                if restored.get("display_name") != original_name:
                    raise ProfileCheckError(
                        "Restored display name mismatch."
                    )

                print(
                    "[PASS] Original display name restored."
                )

            except Exception:
                print(
                    "[WARNING] Automatic restoration failed. "
                    "Check your profile manually."
                )
                raise


async def run_check(
    base_url: str,
    create: bool,
    patch: bool,
) -> None:
    """Run the live profile verification sequence."""

    base_url = validate_local_url(base_url)

    settings = get_settings()

    session = await authenticate(settings)

    print("\n[PASS] Supabase authentication verified.")

    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=20.0,
        follow_redirects=False,
        headers={
            "Authorization": (
                f"Bearer {session.access_token}"
            ),
            "Accept": "application/json",
        },
    ) as client:

        profile = await get_profile(
            client,
            session,
        )

        if profile is None:
            print(
                "[INFO] No profile exists for "
                "this authenticated user."
            )

            if not create:
                print(
                    "Use --create to create one "
                    "with explicit confirmation."
                )
                return

            profile = await create_profile(
                client,
                session,
            )

            print("[PASS] Profile created.")

        else:
            print("[PASS] Existing profile retrieved.")

        verified = await get_profile(
            client,
            session,
        )

        if verified is None:
            raise ProfileCheckError(
                "Profile disappeared after retrieval."
            )

        print("[PASS] Authenticated ownership verified.")
        print("[PASS] Profile response validated.")

        if patch:
            await test_profile_update(
                client,
                session,
                verified,
            )

    print("\nLive profile verification completed.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Verify ChessDNA's live authenticated profile API."
        )
    )

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Local FastAPI server URL.",
    )

    parser.add_argument(
        "--create",
        action="store_true",
        help="Allow creating a missing profile.",
    )

    parser.add_argument(
        "--patch",
        action="store_true",
        help="Test a temporary profile update.",
    )

    args = parser.parse_args()

    try:
        asyncio.run(
            run_check(
                base_url=args.base_url,
                create=args.create,
                patch=args.patch,
            )
        )

    except (
        LiveAuthError,
        ProfileCheckError,
    ) as exc:
        print(f"\n[FAIL] {exc}")
        sys.exit(1)

    except KeyboardInterrupt:
        print("\nLive verification cancelled.")
        sys.exit(130)


if __name__ == "__main__":
    main()
