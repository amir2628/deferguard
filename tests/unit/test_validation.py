"""Unit tests for core.validation: minimum-n guard, monotonicity, distribution shift."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from deferguard.core.validation import (
    DEFAULT_SAFETY_MULTIPLIER,
    DistributionShiftWarning,
    InsufficientCalibrationDataError,
    MonotonicityWarning,
    check_distribution_shift,
    check_minimum_n,
    check_monotonicity,
    derive_minimum_n,
    recommend_alpha,
)


class TestDeriveMinimumN:
    def test_alpha_0_05_default_multiplier(self) -> None:
        # min_n_act_floor(0.05) = ceil(log(0.05/6) / log(0.95)) = 94; * 10 = 940
        assert derive_minimum_n(0.05) == 940

    def test_alpha_0_01_default_multiplier(self) -> None:
        assert derive_minimum_n(0.01) == 6370

    def test_alpha_0_1_default_multiplier(self) -> None:
        assert derive_minimum_n(0.10) == 390

    def test_alpha_0_2_default_multiplier(self) -> None:
        assert derive_minimum_n(0.20) == 160

    def test_smaller_alpha_requires_more_data(self) -> None:
        assert derive_minimum_n(0.01) > derive_minimum_n(0.05) > derive_minimum_n(0.10)

    def test_larger_safety_multiplier_requires_more_data(self) -> None:
        assert derive_minimum_n(0.05, safety_multiplier=20) > derive_minimum_n(
            0.05, safety_multiplier=10
        )

    def test_more_grid_points_requires_more_data(self) -> None:
        # More grid points -> smaller per-candidate delta -> a stricter
        # Clopper-Pearson bound at each candidate -> larger floor.
        assert derive_minimum_n(0.05, n_grid_points=12) > derive_minimum_n(
            0.05, n_grid_points=6
        )

    def test_invalid_alpha_raises(self) -> None:
        with pytest.raises(ValueError):
            derive_minimum_n(0.0)
        with pytest.raises(ValueError):
            derive_minimum_n(1.0)

    def test_invalid_safety_multiplier_raises(self) -> None:
        with pytest.raises(ValueError):
            derive_minimum_n(0.05, safety_multiplier=0.5)


class TestCheckMinimumN:
    def test_passes_at_boundary(self) -> None:
        check_minimum_n(940, 0.05)  # exactly derive_minimum_n(0.05) -> no raise

    def test_raises_below_boundary(self) -> None:
        with pytest.raises(InsufficientCalibrationDataError, match="n=939"):
            check_minimum_n(939, 0.05)

    def test_error_message_is_actionable(self) -> None:
        with pytest.raises(InsufficientCalibrationDataError) as exc_info:
            check_minimum_n(50, 0.01)
        message = str(exc_info.value)
        assert "50" in message
        assert "6370" in message  # derive_minimum_n(0.01)
        assert "tightest alpha" in message


def _independent_tightest_alpha(n, safety_multiplier=DEFAULT_SAFETY_MULTIPLIER, resolution=200_000):
    """Find the tightest feasible alpha via a fine linear scan, as an
    independent cross-check on ``recommend_alpha``'s bisection search.

    ``recommend_alpha`` is *defined* as the numerical inverse of
    ``derive_minimum_n`` -- there is no other ground truth to test it
    against, so referencing ``derive_minimum_n`` here is unavoidable and
    correct (unlike, say, an independently-derivable closed-form risk
    value). What must still be independent is the *search strategy*: a
    bisection-specific bug (wrong initial bounds, wrong update direction,
    an off-by-one that converges to a merely-feasible-but-not-tightest
    value) would not be caught by only checking "is the returned alpha
    feasible" -- see ``TestRecommendAlpha`` below for a worked
    demonstration that a ``recommend_alpha`` which ignores ``n`` entirely
    and always returns 0.99 still passes a bare feasibility check for
    every n tested. A brute-force linear scan is a structurally different
    algorithm from bisection and will disagree with it if the bisection
    itself is broken, even though both call the same oracle function.
    """
    candidates = np.linspace(1e-6, 1 - 1e-6, resolution)
    feasible = [a for a in candidates if derive_minimum_n(a, safety_multiplier) <= n]
    return min(feasible) if feasible else None


class TestRecommendAlpha:
    def test_matches_independent_linear_scan(self) -> None:
        """Regression test for the tautology risk documented on
        ``_independent_tightest_alpha``: checking only
        ``derive_minimum_n(recommend_alpha(n)) <= n`` can't distinguish a
        correct bisection from a ``recommend_alpha`` that always returns
        some arbitrary loose-but-feasible alpha (e.g. a constant 0.99),
        since recommend_alpha's own bisection uses that exact inequality
        as its stopping condition -- of course its output satisfies it.
        Comparing against an independently-computed tightest value (via
        linear scan, not bisection) actually verifies correctness."""
        for n in [20, 30, 50, 100, 200, 1000, 5000]:
            alpha = recommend_alpha(n)
            independent = _independent_tightest_alpha(n)
            if alpha is None or independent is None:
                assert alpha is None and independent is None
                continue
            assert alpha == pytest.approx(independent, abs=1e-4)

    def test_more_data_recommends_tighter_alpha(self) -> None:
        assert recommend_alpha(2000) < recommend_alpha(200) < recommend_alpha(50)

    def test_too_little_data_returns_none(self) -> None:
        assert recommend_alpha(5) is None
        assert recommend_alpha(0) is None

    def test_known_value(self) -> None:
        alpha = recommend_alpha(940)
        assert alpha == pytest.approx(0.05, abs=1e-3)


class TestCheckMonotonicity:
    def test_perfectly_monotonic_signal_passes(self) -> None:
        rng = np.random.default_rng(0)
        n = 200
        true_prob = rng.uniform(0, 1, n)
        signals = true_prob  # signal IS the true probability of correctness
        correct = rng.uniform(0, 1, n) < true_prob
        result = check_monotonicity(signals, correct)
        assert result.is_monotonic
        assert result.spearman_rho > 0

    def test_anti_correlated_signal_fails_and_warns(self) -> None:
        # Deliberately broken: LOWER signal means HIGHER correctness.
        rng = np.random.default_rng(1)
        n = 200
        true_prob = rng.uniform(0, 1, n)
        signals = 1.0 - true_prob  # inverted relationship
        correct = rng.uniform(0, 1, n) < true_prob
        with pytest.warns(MonotonicityWarning):
            result = check_monotonicity(signals, correct)
        assert not result.is_monotonic

    def test_uncorrelated_signal_fails(self) -> None:
        rng = np.random.default_rng(2)
        n = 300
        signals = rng.uniform(0, 1, n)
        correct = rng.uniform(0, 1, n) < 0.5  # independent of signal
        with pytest.warns(MonotonicityWarning):
            result = check_monotonicity(signals, correct)
        assert not result.is_monotonic

    def test_locally_non_monotone_signal_can_fail_trend_check(self) -> None:
        # Globally positively correlated on average, but inverted in the
        # middle range -- the kind of miscalibrated LLM-judge score the
        # spec's open questions worry about. With enough data for the
        # binned Fisher exact test to have power, this fires a significant
        # local reversal even though the global Spearman correlation stays
        # positive.
        rng = np.random.default_rng(3)
        n = 1200
        signals = np.linspace(0, 1, n)
        base_prob = np.where(
            signals < 0.33, signals, np.where(signals < 0.66, 1.0 - signals, signals)
        )
        correct = rng.uniform(0, 1, n) < np.clip(base_prob, 0.02, 0.98)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = check_monotonicity(signals, correct)
        assert result.spearman_rho > 0
        assert result.significant_inversions > 0
        assert not result.is_monotonic

    def test_too_few_examples_raises(self) -> None:
        with pytest.raises(ValueError):
            check_monotonicity(np.array([0.5]), np.array([True]))

    def test_result_message_populated(self) -> None:
        rng = np.random.default_rng(4)
        n = 100
        signals = rng.uniform(0, 1, n)
        correct = rng.uniform(0, 1, n) < signals
        result = check_monotonicity(signals, correct)
        assert result.message


class TestCheckDistributionShift:
    def test_identical_distributions_no_shift(self) -> None:
        rng = np.random.default_rng(5)
        a = rng.uniform(0, 1, 300)
        b = rng.uniform(0, 1, 300)
        result = check_distribution_shift(a, b)
        assert not result.shifted

    def test_clearly_shifted_distributions_detected_and_warns(self) -> None:
        rng = np.random.default_rng(6)
        reference = rng.uniform(0.0, 0.4, 300)
        shifted = rng.uniform(0.6, 1.0, 300)
        with pytest.warns(DistributionShiftWarning):
            result = check_distribution_shift(reference, shifted)
        assert result.shifted
        assert result.pvalue < 0.01

    def test_too_few_examples_raises(self) -> None:
        with pytest.raises(ValueError):
            check_distribution_shift(np.array([0.1]), np.array([0.1, 0.2]))
