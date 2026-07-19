"""Unit tests for signals.ensemble.EnsembleVoteSignal.

Two kinds of checks, matching this project's testing discipline (does an
"expected value" come from an independent source, or a mirror of the
implementation?):

1. Hand-computed literal fractions for a few cases -- exact values worked
   out by hand, not by calling any aggregation code.
2. A genuinely independent cross-check against ``numpy.average(...,
   weights=...)`` for randomized cases -- a different, C-implemented
   library function computing the same weighted-mean identity via a
   different code path than this module's pure-Python ``sum(w*p for ...)``
   loop. This is meaningfully independent (unlike, say, calling the same
   ``scipy.stats`` function the implementation calls): a bug in the
   zip/sum loop here (e.g. an off-by-one, or weights and probabilities
   paired in the wrong order) would very likely disagree with
   ``np.average``, whereas it would NOT be caught by a test that also
   built its "expected" value via the identical zip/sum construction.
"""

from __future__ import annotations

import numpy as np
import pytest

from deferguard.signals import EnsembleVoteSignal


class TestAggregateHandComputed:
    def test_uniform_weights_is_the_mean(self) -> None:
        # (0.9 + 0.8 + 0.95) / 3 = 2.65 / 3, hand-computed.
        result = EnsembleVoteSignal.aggregate([0.9, 0.8, 0.95])
        assert result == pytest.approx(2.65 / 3.0)

    def test_two_agent_unanimous(self) -> None:
        assert EnsembleVoteSignal.aggregate([0.7, 0.7]) == pytest.approx(0.7)

    def test_custom_weights_hand_computed(self) -> None:
        # 0.7*0.9 + 0.3*0.5 = 0.63 + 0.15 = 0.78, hand-computed.
        result = EnsembleVoteSignal.aggregate([0.9, 0.5], weights=[0.7, 0.3])
        assert result == pytest.approx(0.78)

    def test_single_agent_returns_its_own_probability(self) -> None:
        assert EnsembleVoteSignal.aggregate([0.42]) == pytest.approx(0.42)

    def test_all_zero_weight_except_one_agent(self) -> None:
        # A degenerate but valid weight vector: only one agent counts.
        result = EnsembleVoteSignal.aggregate([0.1, 0.9, 0.5], weights=[0.0, 1.0, 0.0])
        assert result == pytest.approx(0.9)


class TestAggregateAgreesWithNumpyAverage:
    @pytest.mark.parametrize("seed", range(20))
    def test_uniform_weights_random_cases(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n = rng.integers(1, 15)
        probs = rng.uniform(0.0, 1.0, n)
        result = EnsembleVoteSignal.aggregate(list(probs))
        independent = np.average(probs)  # uniform weights, numpy's own default
        assert result == pytest.approx(independent)

    @pytest.mark.parametrize("seed", range(20))
    def test_custom_weights_random_cases(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n = rng.integers(2, 10)
        probs = rng.uniform(0.0, 1.0, n)
        raw_weights = rng.uniform(0.1, 1.0, n)
        weights = raw_weights / raw_weights.sum()  # normalize to sum to 1

        result = EnsembleVoteSignal.aggregate(list(probs), weights=list(weights))
        independent = np.average(probs, weights=weights)
        assert result == pytest.approx(independent)


class TestAggregateValidation:
    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            EnsembleVoteSignal.aggregate([])

    def test_probability_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            EnsembleVoteSignal.aggregate([0.5, 1.2])

    def test_probability_below_zero_raises(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            EnsembleVoteSignal.aggregate([-0.1, 0.5])

    def test_weights_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="must match"):
            EnsembleVoteSignal.aggregate([0.5, 0.6], weights=[1.0])

    def test_weights_not_summing_to_one_raises(self) -> None:
        with pytest.raises(ValueError, match="must sum to 1"):
            EnsembleVoteSignal.aggregate([0.5, 0.6], weights=[0.5, 0.6])
