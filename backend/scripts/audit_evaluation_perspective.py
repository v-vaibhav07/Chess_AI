"""ChessDNA AI — Step 36: read-only evaluation perspective audit.

From the backend directory:
  .venv\\Scripts\\python.exe -m scripts.audit_evaluation_perspective --game-id UUID

Authenticates using the existing Supabase test-login helper. Reads one owned PGN
and its stored analysis through authenticated FastAPI endpoints. Samples existing
move scores and independently evaluates BEFORE and AFTER board positions with
local Stockfish. Compares possible score conventions without guessing or
changing any database record.

Never prints or persists passwords, bearer tokens, PGNs, or access tokens.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from uuid import UUID


DEFAULT_ENGINE_PATH = r"C:\chess-engines\stockfish\stockfish-windows-x86-64-universal.exe"
LOCAL_API = "http://127.0.0.1:8000"
MAX_SAMPLES = 20


class AuditError(RuntimeError):
    """User-safe verification failure."""


@dataclass(frozen=True)
class Sample:
    ply: int
    stored_cp: int
    before_white_cp: int
    after_white_cp: int
    mover_white: bool


@dataclass(frozen=True)
class Hypothesis:
    name: str
    median_error_cp: float
    mean_error_cp: float
    sample_count: int


def as_object(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def finite_cp(value: Any) -> int | None:
    """Exclude booleans, invalid values, and very large mate-like scores."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    if abs(value) > 5000:
        return None
    return int(round(value))


def stored_after_score(move: Any) -> tuple[int, str | None] | None:
    """Use the same field precedence as the current reviewInsights.ts graph."""
    record = as_object(move)
    if record is None:
        return None
    nested = next(
        (as_object(record.get(k)) for k in
         ("evaluation_after", "after_evaluation", "position_after", "after")
         if as_object(record.get(k)) is not None),
        None,
    )
    direct = next(
        (finite_cp(record[k]) for k in
         ("evaluation_after_cp", "eval_after_cp", "score_after_cp")
         if k in record and finite_cp(record[k]) is not None),
        None,
    )
    if direct is None and nested is not None:
        direct = next(
            (finite_cp(nested[k]) for k in ("centipawns", "score_cp", "cp")
             if k in nested and finite_cp(nested[k]) is not None),
            None,
        )
    if direct is None:
        return None
    labels = [record.get(k) for k in (
        "evaluation_after_perspective", "score_after_perspective",
        "evaluation_perspective", "score_perspective",
    )]
    if nested is not None:
        labels.extend(nested.get(k) for k in ("perspective", "score_perspective", "pov"))
    for raw in labels:
        if isinstance(raw, str):
            label = raw.casefold().strip()
            if label in ("w", "white"):
                return direct, "white"
            if label in ("b", "black"):
                return direct, "black"
    return direct, None


def pick_sample_plies(move_records: list[Any], max_samples: int = MAX_SAMPLES) -> list[int]:
    """Choose a spread of both colors, including late-game decisions."""
    if not 2 <= max_samples <= 40:
        raise ValueError("max_samples must be between 2 and 40")
    available = [i + 1 for i, row in enumerate(move_records)
                 if stored_after_score(row) is not None]
    if len(available) <= max_samples:
        return available
    # Spread evenly, then explicitly include both colors when available.
    chosen = {
        available[round(i * (len(available) - 1) / (max_samples - 1))]
        for i in range(max_samples)
    }
    if len({x % 2 for x in chosen}) == 1:
        other = next((x for x in available if x % 2 != next(iter(chosen)) % 2), None)
        if other is not None:
            chosen.add(other)
    return sorted(chosen)


def expected_score(sample: Sample, convention: str) -> int:
    """Predict stored score under a timing + viewpoint convention."""
    if "." not in convention:
        raise ValueError("Invalid score hypothesis.")
    timing, perspective = convention.split(".", 1)
    cp = sample.after_white_cp if timing == "after" else sample.before_white_cp
    if timing not in ("before", "after"):
        raise ValueError("Unknown position timing.")
    if perspective == "white":
        return cp
    if perspective == "black":
        return -cp
    if perspective == "mover":
        return cp if sample.mover_white else -cp
    if perspective == "opponent":
        return -cp if sample.mover_white else cp
    raise ValueError("Unknown perspective hypothesis.")


def rank_hypotheses(samples: Iterable[Sample]) -> list[Hypothesis]:
    rows = list(samples)
    if not rows:
        return []
    candidates = [f"{time}.{side}" for time in ("before", "after")
                  for side in ("white", "black", "mover", "opponent")]
    result = []
    for name in candidates:
        errors = [abs(sample.stored_cp - expected_score(sample, name))
                  for sample in rows]
        result.append(Hypothesis(
            name=name,
            median_error_cp=float(statistics.median(errors)),
            mean_error_cp=float(statistics.mean(errors)),
            sample_count=len(rows),
        ))
    return sorted(result, key=lambda h: (h.median_error_cp, h.mean_error_cp))


def describe_confidence(ranking: list[Hypothesis], samples: list[Sample]) -> str:
    """Give only cautious diagnostic interpretation, not a DB migration order."""
    if len(samples) < 8 or len({s.mover_white for s in samples}) != 2:
        return "INCONCLUSIVE: fewer than eight comparable samples or one move color missing."
    first, second = ranking[:2]
    if first.median_error_cp > 220:
        return "INCONCLUSIVE: saved values differ substantially from all sampled engine models."
    clearly_separated = (first.median_error_cp <= 5 and second.median_error_cp >= 25) or (
        second.median_error_cp - first.median_error_cp >= 65
        and second.median_error_cp > 0
        and first.median_error_cp / second.median_error_cp <= 0.65
    )
    if not clearly_separated:
        return "INCONCLUSIVE: competing score conventions fit too similarly."
    return (f"LIKELY: stored scores match '{first.name}' better than alternatives. "
            "Verify the backend source fields before changing persistence or existing reviews.")


def engine_path(explicit: str | None) -> str:
    candidate = explicit or os.environ.get("CHESSDNA_STOCKFISH_PATH", "")
    if candidate:
        if Path(candidate).is_file():
            return candidate
        if shutil.which(candidate):
            return candidate
        raise AuditError("Stockfish executable was not found at the specified path.")
    if Path(DEFAULT_ENGINE_PATH).is_file():
        return DEFAULT_ENGINE_PATH
    located = shutil.which("stockfish")
    if located:
        return located
    raise AuditError("Set CHESSDNA_STOCKFISH_PATH or pass --stockfish PATH.")


def parse_positions(pgn: str, expected_plies: int) -> tuple[list[Any], list[bool]]:
    """Return chess.Board snapshots before and after every PGN move."""
    import io
    import chess.pgn

    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None or game.errors:
        raise AuditError("Saved PGN is invalid or unsupported.")
    board = game.board()
    boards = [board.copy()]
    colors = []
    for move in game.mainline_moves():
        colors.append(bool(board.turn))
        board.push(move)
        boards.append(board.copy())
    if len(colors) != expected_plies:
        raise AuditError("Stored PGN move count does not match analysis payload.")
    return boards, colors


def evaluate_samples(
    pgn: str,
    entries: list[Any],
    executable: str,
    count: int,
) -> list[Sample]:
    """Independent, read-only local Stockfish check. Does not save any analysis."""
    import chess
    import chess.engine

    boards, movers = parse_positions(pgn, len(entries))
    plies = pick_sample_plies(entries, count)
    # Each sample requires the preceding and following position. Cache repeats.
    positions = sorted({i for ply in plies for i in (ply - 1, ply)})
    evaluations: dict[int, int] = {}
    try:
        with chess.engine.SimpleEngine.popen_uci(executable, timeout=15.0) as engine:
            engine.configure({"Threads": 1, "Hash": 32})
            for index in positions:
                score = engine.analyse(
                    boards[index], chess.engine.Limit(time=0.15, depth=10)
                )["score"].pov(chess.WHITE)
                if not score.is_mate():
                    cp = finite_cp(score.score())
                    if cp is not None:
                        evaluations[index] = cp
    except (OSError, RuntimeError, chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
        raise AuditError(f"Local Stockfish evaluation failed ({type(exc).__name__}).") from None
    samples = []
    for ply in plies:
        item = stored_after_score(entries[ply - 1])
        if item is None or (ply - 1) not in evaluations or ply not in evaluations:
            continue
        samples.append(Sample(
            ply=ply,
            stored_cp=item[0],
            before_white_cp=evaluations[ply - 1],
            after_white_cp=evaluations[ply],
            mover_white=movers[ply - 1],
        ))
    return samples


async def main() -> int:
    import httpx
    from app.core.config import get_settings
    from scripts.live_auth import authenticate
    from scripts.live_chess_workflow import LiveWorkflowError, request_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-id", required=True, type=UUID,
                        help="Saved game UUID from your ChessDNA analysis page")
    parser.add_argument("--stockfish", default=None, help="Optional engine executable path")
    parser.add_argument("--samples", type=int, default=MAX_SAMPLES,
                        help="Number of sampled moves (2 to 40; default 20)")
    args = parser.parse_args()
    if not 2 <= args.samples <= 40:
        parser.error("--samples must be between 2 and 40")

    print("\nChessDNA AI — Step 36: read-only Stockfish perspective audit")
    print("No stored game, analysis, fingerprint, or account data will be changed.\n")
    try:
        async with httpx.AsyncClient(base_url=LOCAL_API, timeout=30.0,
                                     follow_redirects=False, trust_env=False) as client:
            await request_json(client, "GET", "/api/v1/health/ready")
            session = await authenticate(get_settings())
            if session is None:
                raise AuditError("Supabase sign-in was cancelled.")
            token = session.access_token
            game = await request_json(client, "GET", f"/api/v1/games/{args.game_id}",
                                      access_token=token)
            report = await request_json(client, "GET", f"/api/v1/analysis/games/{args.game_id}",
                                        access_token=token)
        if str(game.get("id")) != str(args.game_id) or str(report.get("game_id")) != str(args.game_id):
            raise AuditError("Game and analysis identifiers do not match.")
        pgn = game.get("pgn_text")
        payload = as_object(report.get("analysis_payload"))
        entries = payload.get("moves") if payload else None
        if not isinstance(pgn, str) or not isinstance(entries, list) or not entries:
            raise AuditError("This game has no complete saved PGN or analysis moves.")
        count = sum(stored_after_score(entry) is not None for entry in entries)
        explicit = sum(stored_after_score(entry) is not None and
                       stored_after_score(entry)[1] is not None for entry in entries)
        print(f"[PASS] Loaded owner-scoped saved game and analysis; game suffix: {str(args.game_id)[-8:]}")
        print(f"[INFO] {len(entries)} plies; {count} usable scores; {explicit} explicit perspective labels.")
        if count < 2:
            raise AuditError("Not enough comparable stored scores are available.")
        path = engine_path(args.stockfish)
        print(f"[INFO] Checking up to {args.samples} moves against independent local Stockfish evaluations.")
        samples = await asyncio.to_thread(evaluate_samples, pgn, entries, path, args.samples)
        if not samples:
            raise AuditError("No comparable non-mate centipawn samples were available.")
        ranking = rank_hypotheses(samples)
        print(f"[PASS] Compared {len(samples)} positions with fresh engine scores.")
        for candidate in ranking[:5]:
            print(f"[CHECK] {candidate.name:<16} median absolute difference: {candidate.median_error_cp:>7.1f} cp")
        print("[RESULT] " + describe_confidence(ranking, samples))
        print("[INFO] 'after'/'before' means position timing; 'mover'/'opponent' means whose viewpoint.")
        print("[INFO] Re-evaluation at a different depth can vary; this is a diagnostic, not a proof.")
        print("[PASS] Audit complete. No database records changed.")
        return 0
    except (AuditError, LiveWorkflowError, ValueError, httpx.HTTPError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    except (KeyboardInterrupt, EOFError):
        print("[INFO] Audit cancelled.")
        return 130


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
