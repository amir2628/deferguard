"""Unit tests for signals.judge.JudgeScoreSignal.

Like ``LogprobSignal``, the transforms here are simple, single closed-form
expressions (a passthrough-with-validation, and a linear rescale) with no
algorithmic strategy to independently re-derive -- see
test_signals_logprob.py's module docstring for the same reasoning. Expected
values below are hand-computed literals or exact fractions, not a second
implementation of the rescale formula.
"""

from __future__ import annotations

import pytest

from deferguard.signals import JudgeScoreSignal


class TestFromRawScore:
    def test_passes_through_unchanged(self) -> None:
        assert JudgeScoreSignal.from_raw_score(0.73) == pytest.approx(0.73)

    def test_boundary_values_accepted(self) -> None:
        assert JudgeScoreSignal.from_raw_score(0.0) == pytest.approx(0.0)
        assert JudgeScoreSignal.from_raw_score(1.0) == pytest.approx(1.0)

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="outside the expected range"):
            JudgeScoreSignal.from_raw_score(1.5)
        with pytest.raises(ValueError, match="outside the expected range"):
            JudgeScoreSignal.from_raw_score(-0.1)

    def test_custom_valid_range(self) -> None:
        # A judge that scores 1-5 (e.g. a Likert rubric reported as-is).
        assert JudgeScoreSignal.from_raw_score(4.2, valid_range=(1.0, 5.0)) == pytest.approx(4.2)
        with pytest.raises(ValueError, match="outside the expected range"):
            JudgeScoreSignal.from_raw_score(0.5, valid_range=(1.0, 5.0))


class TestFromScaledScore:
    def test_midpoint_of_0_to_10_is_half(self) -> None:
        # (5 - 0) / (10 - 0) = 0.5, exact.
        assert JudgeScoreSignal.from_scaled_score(5, score_range=(0, 10)) == pytest.approx(0.5)

    def test_hand_computed_1_to_10_scale(self) -> None:
        # (8 - 1) / (10 - 1) = 7/9.
        result = JudgeScoreSignal.from_scaled_score(8, score_range=(1, 10))
        assert result == pytest.approx(7.0 / 9.0)

    def test_endpoints_map_to_0_and_1(self) -> None:
        assert JudgeScoreSignal.from_scaled_score(1, score_range=(1, 10)) == pytest.approx(0.0)
        assert JudgeScoreSignal.from_scaled_score(10, score_range=(1, 10)) == pytest.approx(1.0)

    def test_inverted_scale_hand_computed(self) -> None:
        # A "risk" scale where LOWER is more confident: raw normalized
        # value (2-0)/(10-0) = 0.2, inverted -> 1 - 0.2 = 0.8.
        result = JudgeScoreSignal.from_scaled_score(
            2, score_range=(0, 10), higher_is_more_confident=False
        )
        assert result == pytest.approx(0.8)

    def test_inverted_scale_endpoints_swap(self) -> None:
        lo = JudgeScoreSignal.from_scaled_score(0, score_range=(0, 10), higher_is_more_confident=False)
        hi = JudgeScoreSignal.from_scaled_score(10, score_range=(0, 10), higher_is_more_confident=False)
        assert lo == pytest.approx(1.0)
        assert hi == pytest.approx(0.0)

    def test_invalid_range_raises(self) -> None:
        with pytest.raises(ValueError, match="hi > lo"):
            JudgeScoreSignal.from_scaled_score(5, score_range=(10, 1))
        with pytest.raises(ValueError, match="hi > lo"):
            JudgeScoreSignal.from_scaled_score(5, score_range=(5, 5))

    def test_score_outside_range_raises(self) -> None:
        with pytest.raises(ValueError, match="outside score_range"):
            JudgeScoreSignal.from_scaled_score(11, score_range=(1, 10))
