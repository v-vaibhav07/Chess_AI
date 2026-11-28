"""Step 36 read-only evaluation audit's parser and hypothesis tests.

The tests use synthetic scores only: no authentication, real Stockfish, or DB.
"""
from __future__ import annotations

import pytest

from scripts.audit_evaluation_perspective import (
    Sample,
    describe_confidence,
    expected_score,
    finite_cp,
    pick_sample_plies,
    rank_hypotheses,
    stored_after_score,
)


def test_direct_cp_without_perspective():
    assert stored_after_score({"evaluation_after_cp": -125}) == (-125, None)


def test_nested_score_with_explicit_white_perspective():
    assert stored_after_score({"evaluation_after": {"centipawns": 75, "perspective": "white"}}) == (75, "white")


def test_direct_score_with_explicit_black_perspective():
    assert stored_after_score({"evaluation_after_cp": -75, "evaluation_after_perspective": "BLACK"}) == (-75, "black")


def test_unusable_scores_are_ignored():
    assert stored_after_score({"evaluation_after_cp": True}) is None
    assert stored_after_score({"evaluation_after_cp": 11000}) is None
    assert stored_after_score({"evaluation_after_cp": float("nan")}) is None
    assert stored_after_score({"irrelevant": 22}) is None
    assert finite_cp(float("inf")) is None


def test_sample_selector_covers_early_late_and_both_colors():
    entries = [{"evaluation_after_cp": i} for i in range(127)]
    plies = pick_sample_plies(entries, 20)
    assert plies[0] == 1
    assert plies[-1] == 127
    assert len(plies) <= 21
    assert {ply % 2 for ply in plies} == {0, 1}


def test_sample_selector_skips_unscored():
    entries = [{"evaluation_after_cp": 1}, {}, {}, {"evaluation_after_cp": 5}]
    assert pick_sample_plies(entries) == [1, 4]


def test_invalid_sample_budget_rejected():
    with pytest.raises(ValueError):
        pick_sample_plies([{}], 1)


def make_samples(convention: str) -> list[Sample]:
    result = []
    for ply in range(1, 21):
        before = 300 + 13 * ply + (ply % 3) * 29
        after = before - 50 + (ply % 5) * 22
        baseline = Sample(ply, 0, before, after, ply % 2 == 1)
        result.append(Sample(ply, expected_score(baseline, convention), before, after, ply % 2 == 1))
    return result


@pytest.mark.parametrize("convention", [
    "after.white", "after.black", "after.mover", "after.opponent",
    "before.white", "before.black", "before.mover", "before.opponent",
])
def test_hypothesis_recovers_known_synthetic_convention(convention: str):
    candidates = rank_hypotheses(make_samples(convention))
    assert candidates[0].name == convention
    assert candidates[0].median_error_cp == 0


def test_hypothesis_has_no_samples():
    assert rank_hypotheses([]) == []


def test_inconclusive_with_few_samples():
    samples = make_samples("after.mover")[:4]
    assert "INCONCLUSIVE" in describe_confidence(rank_hypotheses(samples), samples)


def test_inconclusive_if_competing_modes_close():
    samples = [Sample(i, 0, 0, 0, i % 2 == 1) for i in range(1, 17)]
    assert "INCONCLUSIVE" in describe_confidence(rank_hypotheses(samples), samples)


def test_likely_with_separated_convention():
    samples = make_samples("after.mover")
    outcome = describe_confidence(rank_hypotheses(samples), samples)
    assert "LIKELY" in outcome and "after.mover" in outcome
