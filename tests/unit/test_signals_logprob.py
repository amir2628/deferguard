"""Unit tests for signals.logprob.LogprobSignal.

The underlying formula (``exp(mean(logprobs))``) is a single closed-form
expression with no search loop, no weighting scheme, and no algorithmic
strategy to independently re-derive the way e.g. a Clopper-Pearson bound
has two genuinely different computational routes (beta-quantile vs.
binomial-CDF bisection, see core/risk_control.py's test suite). For a
formula this simple, "independent" means hand-computed literal constants
for cases whose exact value is knowable without running the code at all
(``exp(0) == 1``, ``exp(-1) == 1/e``), not a second implementation of the
same one-line arithmetic.
"""

from __future__ import annotations

import math

import pytest

from deferguard.signals import LogprobSignal

ONE_OVER_E = 0.36787944117144233  # 1/e, a mathematical constant, looked up independently


class TestFromTokenLogprobs:
    def test_all_zero_logprobs_gives_certainty(self) -> None:
        # exp(0) == 1 exactly, regardless of how many zero-logprob tokens.
        assert LogprobSignal.from_token_logprobs([0.0, 0.0, 0.0]) == pytest.approx(1.0)

    def test_uniform_negative_one_gives_one_over_e(self) -> None:
        # mean([-1, -1, -1]) == -1, exp(-1) == 1/e.
        assert LogprobSignal.from_token_logprobs([-1.0, -1.0, -1.0]) == pytest.approx(
            ONE_OVER_E
        )

    def test_single_token(self) -> None:
        assert LogprobSignal.from_token_logprobs([-1.0]) == pytest.approx(ONE_OVER_E)

    def test_mixed_logprobs_hand_computed(self) -> None:
        # mean([0, -2]) == -1, exp(-1) == 1/e.
        assert LogprobSignal.from_token_logprobs([0.0, -2.0]) == pytest.approx(ONE_OVER_E)

    def test_more_negative_logprobs_give_lower_signal(self) -> None:
        high = LogprobSignal.from_token_logprobs([-0.01, -0.01])
        low = LogprobSignal.from_token_logprobs([-5.0, -5.0])
        assert high > low

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            LogprobSignal.from_token_logprobs([])

    def test_positive_logprob_raises(self) -> None:
        with pytest.raises(ValueError, match="<= 0"):
            LogprobSignal.from_token_logprobs([-0.1, 0.5])


class TestFromSequenceLogprob:
    def test_hand_computed(self) -> None:
        # total=-3, n=3 -> mean=-1 -> exp(-1) == 1/e.
        assert LogprobSignal.from_sequence_logprob(-3.0, 3) == pytest.approx(ONE_OVER_E)

    def test_zero_total_gives_certainty(self) -> None:
        assert LogprobSignal.from_sequence_logprob(0.0, 5) == pytest.approx(1.0)

    def test_agrees_with_from_token_logprobs_for_uniform_case(self) -> None:
        # Cross-check between the two entry points, not an independent
        # oracle (both call the same math.exp(mean) internally) -- this
        # just verifies the two public methods are consistent with each
        # other, which is a real (if narrow) thing worth checking since
        # they're documented as equivalent for the uniform-logprob case.
        per_token = LogprobSignal.from_token_logprobs([-2.0, -2.0, -2.0, -2.0])
        from_total = LogprobSignal.from_sequence_logprob(-8.0, 4)
        assert per_token == pytest.approx(from_total)

    def test_zero_tokens_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            LogprobSignal.from_sequence_logprob(-1.0, 0)

    def test_positive_total_raises(self) -> None:
        with pytest.raises(ValueError, match="<= 0"):
            LogprobSignal.from_sequence_logprob(0.5, 3)

    def test_matches_manual_math_exp_call(self) -> None:
        """NOT an independent oracle -- flagged explicitly rather than left
        implicit, per this project's own testing discipline. ``math.exp(total
        / n)`` is not a second algorithm, it is the literal target formula
        (there is no alternate way to compute a mean-then-exponentiate that
        could be subtly wrong in a way this would fail to mirror, unlike e.g.
        a Clopper-Pearson bound's several genuinely different parameterizations).
        This assertion only guards against a copy-paste/refactor accidentally
        changing the call site (e.g. swapping the division operands) without
        touching the implementation to match -- a regression check, not a
        correctness proof. The real independent checks for this module are
        the hand-computed literal-constant cases above (exp(0)=1, exp(-1)=1/e).
        """
        total, n = -4.2, 7
        expected = math.exp(total / n)
        assert LogprobSignal.from_sequence_logprob(total, n) == pytest.approx(expected)
