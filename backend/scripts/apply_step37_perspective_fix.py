"""ChessDNA AI Step 37: apply a verified, minimal score-perspective fix.

Run from backend: python -m scripts.apply_step37_perspective_fix --check
Then: python -m scripts.apply_step37_perspective_fix --apply

This script edits *only* app/services/analysis_persistence.py (with a backup).
It does not connect to a database, call an API, or reanalyze any game.
It deliberately refuses to patch unrecognized source code.
"""
from __future__ import annotations

import argparse
import ast
import pathlib
import shutil
import sys

MODULE_ROOT = pathlib.Path(__file__).resolve().parents[1]
TARGET = MODULE_ROOT / "app" / "services" / "analysis_persistence.py"
BACKUP = TARGET.with_name(TARGET.name + ".step37.bak")
MARKER = "ChessDNA Step 37: explicit mover-relative evaluation metadata"

# The analysis pipeline's stored evaluation_before and evaluation_after come
# from MoveAssessment, where both scores are converted to the moving side's POV.
# They must be tagged, not negated, at persistence time. 'fen_before' is the
# authoritative turn marker (works with FEN start positions, not just parity).
HELPER = '''

# ChessDNA Step 37: explicit mover-relative evaluation metadata

def _annotate_evaluation_perspective(records):
    """Make safe copies and label serialized MoveAssessment score viewpoints.

    Both evaluation_before and evaluation_after represent the mover's POV.
    Determine the mover from FEN, not move parity; alternate-start PGNs work.
    Scores, mate distances, CPL, move grades and original payload are unchanged.
    Malformed/ambiguous source records stay unlabelled for review, never guessed.
    """
    from copy import deepcopy

    updated = deepcopy(records)
    if not isinstance(updated, list):
        return updated

    for game in updated:
        if not isinstance(game, dict):
            continue
        moves = game.get("moves")
        if not isinstance(moves, list):
            continue
        labeled = 0
        for entry in moves:
            if not isinstance(entry, dict):
                continue
            before = entry.get("fen_before")
            after = entry.get("fen_after")
            if not isinstance(before, str) or not isinstance(after, str):
                continue
            before_fields = before.split()
            after_fields = after.split()
            if len(before_fields) < 2 or len(after_fields) < 2:
                continue
            turn = before_fields[1]
            following = after_fields[1]
            if turn not in ("w", "b") or following != ("b" if turn == "w" else "w"):
                continue
            perspective = "white" if turn == "w" else "black"
            mover = entry.get("mover")
            if isinstance(mover, str) and mover.strip().lower() not in (perspective, turn):
                continue
            # Protect metadata from contradictory source labels; never relabel.
            conflicting = False
            for which in ("before", "after"):
                nested = entry.get("evaluation_" + which)
                supplied = entry.get("evaluation_" + which + "_perspective")
                if isinstance(nested, dict) and nested.get("perspective") is not None:
                    supplied = nested.get("perspective")
                if isinstance(supplied, str) and supplied.lower() not in (perspective, turn):
                    conflicting = True
                    break
                if supplied is not None and not isinstance(supplied, str):
                    conflicting = True
                    break
            if conflicting:
                continue
            for which in ("before", "after"):
                nested = entry.get("evaluation_" + which)
                if not isinstance(nested, dict):
                    continue
                if not any(k in nested for k in ("centipawns", "mate_in", "mate_winner")):
                    continue
                nested["perspective"] = perspective
                entry["evaluation_" + which + "_perspective"] = perspective
                labeled += 1
        if labeled:
            game["evaluation_perspective_contract"] = "mover_relative.v1"
    return updated
'''


def find_insertion_point(source: str) -> tuple[int, str]:
    """Find a safe point after a single- or multiline assignment.

    Returns (zero-based insertion index, exact indentation).
    Never inserts code inside a multiline statement.
    """
    parsed = ast.parse(source, filename=str(TARGET))
    funcs = [
        node for node in parsed.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "persist_analysis_result"
    ]
    if len(funcs) != 1:
        raise ValueError(
            "Expected exactly one persist_analysis_result() function; "
            "no file was changed."
        )

    matches: list[ast.Assign] = []
    for node in ast.walk(funcs[0]):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, (ast.Tuple, ast.List)) or len(target.elts) != 2:
            continue
        if not all(isinstance(item, ast.Name) for item in target.elts):
            continue
        if [item.id for item in target.elts] != ["payload", "records"]:
            continue
        call = node.value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "validate_analysis_payload"
        ):
            matches.append(node)

    if not matches:
        raise ValueError(
            "Could not find the exact 'payload, records = "
            "validate_analysis_payload(...)' assignment inside "
            "persist_analysis_result(). Please share that function's "
            "source so the patch can be tailored safely. No file was changed."
        )
    if len(matches) > 1:
        raise ValueError(
            "Found multiple matching assignments; refusing ambiguous "
            "insertion. No file was changed."
        )

    match = matches[0]
    if match.end_lineno is None:
        raise ValueError("Could not determine the statement end; no file was changed.")

    lines = source.splitlines(keepends=True)
    first_line = lines[match.lineno - 1]
    indent = first_line[:len(first_line) - len(first_line.lstrip())]
    if not indent:
        raise ValueError("Unrecognized indentation; no file was changed.")
    if match.end_lineno > len(lines):
        raise ValueError("Invalid statement line range; no file was changed.")
    if not lines[match.end_lineno - 1].endswith(("\n", "\r")):
        raise ValueError("Expected newline after assignment; no file was changed.")
    # For a multiline assignment, end_lineno is the last line belonging
    # to its AST node. Inserting at index end_lineno places code AFTER it.
    return match.end_lineno, indent


def patched_source(source: str) -> str:
    if MARKER in source:
        if (
            "def _annotate_evaluation_perspective(" not in source
            or "records = _annotate_evaluation_perspective(records)" not in source
        ):
            raise ValueError(
                "Found a partial Step 37 marker; refusing to assume the "
                "patch is complete. No file was changed."
            )
        return source

    insertion_index, indent = find_insertion_point(source)
    newline = "\r\n" if "\r\n" in source else "\n"
    lines = source.splitlines(keepends=True)
    lines.insert(
        insertion_index,
        indent + "records = _annotate_evaluation_perspective(records)" + newline,
    )
    candidate = "".join(lines) + HELPER.replace("\n", newline)
    ast.parse(candidate, filename=str(TARGET))
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verify patchability without changing files")
    group.add_argument("--apply", action="store_true", help="Apply the source patch, keeping a backup")
    args = parser.parse_args()

    if not TARGET.is_file():
        print("[FAIL] Expected file not found:", TARGET)
        return 1
    try:
        original_bytes = TARGET.read_bytes()
        source = original_bytes.decode("utf-8-sig")
        candidate = patched_source(source)
        if candidate == source:
            print("[PASS] Step 37 metadata patch is already present; no changes needed.")
            return 0
        if args.check:
            print("[PASS] Persistence source recognized. Safe patch is ready; no file changed.")
            return 0
        if BACKUP.exists():
            print("[FAIL] An existing backup would be overwritten:", BACKUP)
            return 1
        shutil.copy2(TARGET, BACKUP)
        try:
            TARGET.write_bytes((b"\xef\xbb\xbf" if original_bytes.startswith(b"\xef\xbb\xbf") else b"") + candidate.encode("utf-8"))
            compile(TARGET.read_bytes(), str(TARGET), "exec")
        except Exception:
            shutil.copy2(BACKUP, TARGET)
            raise
        print("[PASS] Explicit mover perspective metadata added at the persistence boundary.")
        print("[PASS] Previous source backed up at:", BACKUP)
        print("[INFO] Database unchanged. Reanalysis is required to update an existing saved review.")
        return 0
    except (ValueError, SyntaxError, UnicodeError, OSError) as exc:
        print("[FAIL] Safe patch was not applied:", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
