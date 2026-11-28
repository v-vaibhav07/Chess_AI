"""ChessDNA AI — optional live end-to-end PGN + Stockfish verification.

Usage from backend/:
    python -m scripts.live_chess_workflow
    python -m scripts.live_chess_workflow --run

The default mode only reads data. --run additionally requires typing RUN
before importing a sample PGN and persisting its analysis.

Credentials are requested by the existing scripts.live_auth helper; this
module never prints, saves, or sends them outside Supabase and local FastAPI.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from uuid import UUID

import httpx

from app.core.config import get_settings
from app.services.pgn_parser import parse_pgn
from scripts.live_auth import authenticate


BASE_URL = "http://127.0.0.1:8000"
PLAYER_NAME = "ChessDNA_E2E_White"
SCHEMA_VERSION = "chessdna.analysis.v1"

# A fixed, legal game: subsequent runs exercise duplicate-safe importing.
SAMPLE_PGN = """[Event "ChessDNA E2E Verification"]
[Site "Local"]
[Date "2026.11.24"]
[Round "1"]
[White "ChessDNA_E2E_White"]
[Black "ChessDNA_E2E_Black"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""


class LiveWorkflowError(RuntimeError):
    """Safe explanation of a failed live verification step."""


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    game_id: UUID
    import_status: str
    moves_analyzed: int
    positions_evaluated: int
    fingerprint_status: str


def confirmed(answer: str) -> bool:
    """Require deliberate, exact consent to write test data."""
    return answer == "RUN"


def require_uuid(value: object, label: str) -> UUID:
    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise LiveWorkflowError(f"Invalid {label} returned by the API.") from exc


def require_dict(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise LiveWorkflowError(f"Invalid {label} returned by the API.")
    return value


async def request_json(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    access_token: str | None = None,
    **kwargs,
) -> dict:
    """Send a request to local FastAPI without logging authorization data."""
    headers = dict(kwargs.pop("headers", {}) or {})
    if access_token is not None:
        headers["Authorization"] = f"Bearer {access_token}"

    try:
        response = await client.request(
            method, path, headers=headers, **kwargs
        )
    except httpx.RequestError as exc:
        raise LiveWorkflowError(
            f"Cannot reach local FastAPI ({type(exc).__name__}). "
            "Check that Uvicorn is running on port 8000."
        ) from None

    if response.status_code != 200:
        detail = ""
        try:
            error_payload = response.json()
            if isinstance(error_payload, dict):
                raw_detail = error_payload.get("detail")
                if isinstance(raw_detail, str):
                    detail = raw_detail[:180]
        except ValueError:
            pass

        raise LiveWorkflowError(
            f"{method} {path} returned HTTP {response.status_code}. "
            f"{detail}".strip()
        )

    try:
        return require_dict(response.json(), "JSON response")
    except ValueError as exc:
        raise LiveWorkflowError("FastAPI returned invalid JSON.") from exc


async def check_database_ready(client: httpx.AsyncClient) -> None:
    data = await request_json(client, "GET", "/api/v1/health/ready")
    if data.get("status") != "ready" or data.get("database") != "connected":
        raise LiveWorkflowError("FastAPI is running but PostgreSQL is not ready.")
    print("[PASS] Local FastAPI and PostgreSQL readiness verified.")


async def check_player_profile(
    client: httpx.AsyncClient, access_token: str, user_id: UUID
) -> None:
    try:
        data = await request_json(
            client, "GET", "/api/v1/players/me", access_token=access_token
        )
    except LiveWorkflowError as exc:
        if "HTTP 404" in str(exc):
            raise LiveWorkflowError(
                "Your test account needs a profile. Run: "
                "python -m scripts.live_profile_check --create"
            ) from None
        raise

    if require_uuid(data.get("id"), "profile ID") != user_id:
        raise LiveWorkflowError("Profile does not match the verified JWT user.")
    print("[PASS] Authenticated player profile belongs to this user.")


async def execute_workflow(
    client: httpx.AsyncClient,
    access_token: str,
) -> WorkflowResult:
    """Perform exactly one small, idempotent, authenticated test workflow."""
    parsed = parse_pgn(SAMPLE_PGN)[0]
    expected_hash = parsed.pgn_sha256
    expected_plies = parsed.ply_count
    expected_positions = expected_plies + 1

    imported = await request_json(
        client,
        "POST",
        "/api/v1/games/import/pgn",
        access_token=access_token,
        content=SAMPLE_PGN.encode("utf-8"),
        headers={"Content-Type": "application/x-chess-pgn"},
    )
    items = imported.get("games")
    if imported.get("total_games") != 1 or not isinstance(items, list) or len(items) != 1:
        raise LiveWorkflowError("PGN import returned an unexpected game count.")

    item = require_dict(items[0], "PGN import item")
    import_status = item.get("status")
    if import_status not in {"imported", "duplicate"}:
        raise LiveWorkflowError("PGN import did not confirm imported/duplicate status.")
    if item.get("pgn_sha256") != expected_hash:
        raise LiveWorkflowError("PGN import fingerprint differs from local parser.")
    if imported.get("imported_count") != int(import_status == "imported"):
        raise LiveWorkflowError("PGN import count does not match its status.")
    if imported.get("duplicate_count") != int(import_status == "duplicate"):
        raise LiveWorkflowError("PGN duplicate count does not match its status.")

    game_id = require_uuid(item.get("game_id"), "game ID")
    print(f"[PASS] PGN saved ({import_status}); game ID suffix: {str(game_id)[-8:]}")

    game = await request_json(
        client, "GET", f"/api/v1/games/{game_id}", access_token=access_token
    )
    if require_uuid(game.get("id"), "stored game ID") != game_id:
        raise LiveWorkflowError("Stored game ID does not match the import result.")
    if game.get("pgn_sha256") != expected_hash:
        raise LiveWorkflowError("Stored PGN fingerprint does not match the original.")
    print("[PASS] Imported game retrieved from PostgreSQL.")

    analysis = await request_json(
        client,
        "POST",
        "/api/v1/analysis/run",
        access_token=access_token,
        json={"game_ids": [str(game_id)], "player_name": PLAYER_NAME},
        timeout=120.0,
    )
    if analysis.get("saved_game_count") != 1:
        raise LiveWorkflowError("Analysis did not confirm one saved game.")
    if analysis.get("analyzed_plies") != expected_plies:
        raise LiveWorkflowError("Analysis returned an unexpected move count.")
    if analysis.get("positions_evaluated") != expected_positions:
        raise LiveWorkflowError("Analysis returned an unexpected position count.")
    if analysis.get("schema_version") != SCHEMA_VERSION:
        raise LiveWorkflowError("Analysis schema version does not match.")

    fingerprint_id = require_uuid(analysis.get("fingerprint_id"), "fingerprint ID")
    print("[PASS] Real Stockfish analysis completed and saved.")

    details = await request_json(
        client,
        "GET",
        f"/api/v1/analysis/games/{game_id}",
        access_token=access_token,
    )
    payload = require_dict(details.get("analysis_payload"), "stored analysis payload")
    move_records = payload.get("moves")
    if (
        require_uuid(details.get("game_id"), "analysis game ID") != game_id
        or details.get("status") != "completed"
        or details.get("player_color") != "white"
        or details.get("moves_analyzed") != expected_plies
        or details.get("positions_evaluated") != expected_positions
        or not isinstance(move_records, list)
        or len(move_records) != expected_plies
    ):
        raise LiveWorkflowError("Saved move-by-move analysis is incomplete.")
    print(f"[PASS] Saved analysis retrieved ({len(move_records)} moves).")

    fingerprint = await request_json(
        client,
        "GET",
        "/api/v1/analysis/fingerprint",
        access_token=access_token,
        params={"player_name": PLAYER_NAME},
    )
    fingerprint_payload = require_dict(
        fingerprint.get("fingerprint_payload"), "fingerprint payload"
    )
    fingerprint_summary = require_dict(
        fingerprint_payload.get("decision_fingerprint"), "Decision Fingerprint"
    )
    if (
        require_uuid(fingerprint.get("id"), "saved fingerprint ID") != fingerprint_id
        or fingerprint.get("player_name") != PLAYER_NAME.casefold()
        or fingerprint.get("schema_version") != SCHEMA_VERSION
        or fingerprint.get("analyzed_games") != 1
        or fingerprint_summary.get("status") != analysis.get("fingerprint_status")
    ):
        raise LiveWorkflowError("Saved Decision Fingerprint does not match analysis.")
    print("[PASS] Decision Fingerprint snapshot retrieved from PostgreSQL.")

    game_after = await request_json(
        client, "GET", f"/api/v1/games/{game_id}", access_token=access_token
    )
    if game_after.get("analysis_status") != "completed":
        raise LiveWorkflowError("Source game was not marked as analyzed.")
    print("[PASS] Source game analysis status updated to completed.")

    return WorkflowResult(
        game_id=game_id,
        import_status=import_status,
        moves_analyzed=expected_plies,
        positions_evaluated=expected_positions,
        fingerprint_status=str(fingerprint_summary["status"]),
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Ask for confirmation, then import and analyze one test game.",
    )
    args = parser.parse_args()

    print("\nChessDNA AI — Live PGN and Stockfish Verification")
    print("The test uses only your local API and existing Supabase account.")
    print("No credentials or tokens will be printed or saved.\n")

    try:
        async with httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=False,
            trust_env=False,
        ) as client:
            await check_database_ready(client)

            # Uses the existing password prompt and verified-JWT code.
            live_session = await authenticate(get_settings())
            if live_session is None:
                raise LiveWorkflowError("Supabase login was cancelled.")
            user_id = require_uuid(live_session.user_id, "authenticated user ID")
            await check_player_profile(client, live_session.access_token, user_id)

            parsed = parse_pgn(SAMPLE_PGN)[0]
            print(f"[INFO] Sample PGN: {parsed.ply_count} plies, one game, player {PLAYER_NAME}.")

            if not args.run:
                print("\n[PASS] Read-only preflight completed; no test game was written.")
                print("To import and analyze it, run:")
                print("  .venv\\Scripts\\python.exe -m scripts.live_chess_workflow --run")
                return 0

            print("\nThis action WRITES a test game and analysis to your Supabase database.")
            print("Re-running it reuses the same game fingerprint and updates its analysis.")
            answer = input("Type RUN to continue (anything else cancels): ").strip()
            if not confirmed(answer):
                print("[INFO] Cancelled; no PGN import or analysis requested.")
                return 0

            outcome = await execute_workflow(client, live_session.access_token)
            print("\n[PASS] LIVE END-TO-END WORKFLOW COMPLETED.")
            print(
                f"[INFO] Moves={outcome.moves_analyzed}, "
                f"positions={outcome.positions_evaluated}, "
                f"fingerprint={outcome.fingerprint_status}."
            )
            print("[INFO] One game is insufficient for recurring weakness clustering; this is expected.")
            return 0
    except (LiveWorkflowError, httpx.HTTPError) as exc:
        print(f"\n[FAIL] {exc}")
        print("[INFO] If the import completed, its test game may already be stored.")
        print("[INFO] Re-run --run safely after fixing the issue; duplicate imports are supported.")
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\n[INFO] Verification cancelled.")
        return 130


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
