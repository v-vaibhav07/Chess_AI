"""Step 37 regression tests: schema metadata only; no Stockfish, DB, or network.

Run after `python -m scripts.apply_step37_perspective_fix --apply`.
"""
from __future__ import annotations

import inspect

import pytest

from app.services.analysis_persistence import (
    _annotate_evaluation_perspective,
    persist_analysis_result,
)

WHITE_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
BLACK_FEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
NEXT_WHITE_FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"


def mk_move(before=WHITE_FEN, after=BLACK_FEN, mover="white", before_cp=15, after_cp=8):
    return {
        "fen_before": before,
        "fen_after": after,
        "mover": mover,
        "classification": "good",
        "centipawn_loss": 7,
        "evaluation_before": {"centipawns": before_cp, "mate_in": None, "mate_winner": None},
        "evaluation_after": {"centipawns": after_cp, "mate_in": None, "mate_winner": None},
    }


def test_white_move_scores_labeled_white():
    result = _annotate_evaluation_perspective([{"moves": [mk_move()]}])
    move = result[0]["moves"][0]
    assert move["evaluation_before"]["perspective"] == "white"
    assert move["evaluation_after"]["perspective"] == "white"
    assert move["evaluation_after_perspective"] == "white"
    assert result[0]["evaluation_perspective_contract"] == "mover_relative.v1"


def test_black_move_scores_labeled_black_not_sign_flipped():
    result = _annotate_evaluation_perspective([{"moves": [mk_move(
        BLACK_FEN, NEXT_WHITE_FEN, "black", before_cp=-205, after_cp=-237,
    )]}])
    move = result[0]["moves"][0]
    assert move["evaluation_before"]["perspective"] == "black"
    assert move["evaluation_after"]["perspective"] == "black"
    assert move["evaluation_after"]["centipawns"] == -237
    assert move["evaluation_before"]["centipawns"] == -205
    assert move["centipawn_loss"] == 7
    assert move["classification"] == "good"


def test_original_records_are_not_mutated():
    source = [{"moves": [mk_move()]}]
    updated = _annotate_evaluation_perspective(source)
    assert updated is not source
    assert updated[0]["moves"] is not source[0]["moves"]
    assert "perspective" not in source[0]["moves"][0]["evaluation_after"]


def test_reversed_black_start_fen_is_not_assumed_to_be_white():
    result = _annotate_evaluation_perspective([{"moves": [mk_move(
        BLACK_FEN, NEXT_WHITE_FEN, "black",
    )]}])
    assert result[0]["moves"][0]["evaluation_after_perspective"] == "black"


def test_unknown_or_conflicting_fen_is_not_guessed():
    records = [{"moves": [
        mk_move(before="invalid", after=BLACK_FEN),
        mk_move(before=WHITE_FEN, after=WHITE_FEN),
        mk_move(before=WHITE_FEN, after=BLACK_FEN, mover="black"),
    ]}]
    result = _annotate_evaluation_perspective(records)
    assert all("evaluation_after_perspective" not in x for x in result[0]["moves"])
    assert "evaluation_perspective_contract" not in result[0]


def test_existing_conflicting_metadata_is_not_overwritten():
    entry = mk_move()
    entry["evaluation_after"]["perspective"] = "black"
    result = _annotate_evaluation_perspective([{"moves": [entry]}])
    assert result[0]["moves"][0]["evaluation_after"]["perspective"] == "black"
    assert "evaluation_perspective_contract" not in result[0]


def test_scores_with_mate_info_keep_values():
    entry = mk_move()
    entry["evaluation_after"] = {"centipawns": None, "mate_in": 3, "mate_winner": "white"}
    result = _annotate_evaluation_perspective([{"moves": [entry]}])
    assert result[0]["moves"][0]["evaluation_after"]["mate_in"] == 3
    assert result[0]["moves"][0]["evaluation_after"]["perspective"] == "white"


def test_empty_and_unscored_records_are_safe():
    assert _annotate_evaluation_perspective([]) == []
    assert _annotate_evaluation_perspective([{"moves": []}]) == [{"moves": []}]
    entry = mk_move()
    del entry["evaluation_after"]
    updated = _annotate_evaluation_perspective([{"moves": [entry]}])
    assert "evaluation_after_perspective" not in updated[0]["moves"][0]


def test_persistence_calls_labeling_helper_before_upsert():
    """Regression guard: an unconnected helper is not a working bug fix."""
    source = inspect.getsource(persist_analysis_result)
    assert "records = _annotate_evaluation_perspective(records)" in source
