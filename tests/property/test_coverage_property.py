"""Property-based tests (hypothesis) for the CRC threshold selection.

Per spec section 7.3, two kinds of properties:

1. **No crash / sensible output**: threshold computation never crashes or
   returns a nonsensical value across a wide range of generated inputs,
   including adversarial ones that don't satisfy CRC's assumptions.
2. **Coverage property**: the finite-sample-corrected selective risk of
   any *achieved* threshold never exceeds alpha (a deterministic
   by-construction invariant -- a fast, exhaustive regression check on the
   selection algorithm itself), plus a lighter-weight statistical
   Monte-Carlo check (varying the data-generating process via hypothesis,
   not just the fixed scenarios in the coverage-validation suite) that
   held-out empirical coverage does not blow past alpha for well-behaved
   (monotonic) generative processes. The heavy, first-class statistical
   proof with a full alpha-value table lives in
   ``tests/coverage_validation/synthetic/`` -- this file is the broad,
   cheap sweep that should catch a broken invariant immediately, before
   the slower suite even runs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy import optimize, stats

from deferguard.core.risk_control import N_GRID_POINTS, ConformalRiskControl

crc = ConformalRiskControl()


def _independent_clopper_pearson_ucb(k_act: int, n_act: int, delta: float) -> float:
    """Clopper-Pearson upper bound via direct bisection on the binomial CDF,
    independent of ``select_threshold``'s ``scipy.stats.beta.ppf`` call.

    Both routes implement the same well-known identity (the Clopper-Pearson
    upper bound is the p solving ``P(Binomial(n_act, p) <= k_act) = delta``,
    and the regularized incomplete beta function gives a closed form for
    that CDF) -- but they exercise different scipy code paths. A
    parameterization bug in the production call (e.g. swapped
    successes/failures, an off-by-one in the ``+1``/``-k_act`` terms) would
    very likely disagree with this independent root-find, whereas a second
    call to ``beta.ppf`` with the same (buggy) arguments would silently
    agree with the first. See ``tests/unit/test_risk_control.py``'s
    ``test_alpha_0_4_selects_largest_passing_candidate_not_first`` for the
    cross-check that these two methods agree to full precision on a worked
    example.
    """
    if k_act == n_act:
        return 1.0
    return optimize.brentq(
        lambda p: stats.binom.cdf(k_act, n_act, p) - delta, 1e-12, 1 - 1e-12
    )


@st.composite
def signal_loss_arrays(draw, min_size=1, max_size=200):
    """Arbitrary (signals, losses) pairs of equal length -- no assumption
    that signal and loss are related in any way (adversarial by default)."""
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    signals = draw(
        st.lists(
            st.floats(
                min_value=-1e6,
                max_value=1e6,
                allow_nan=False,
                allow_infinity=False,
                width=32,
            ),
            min_size=n,
            max_size=n,
        )
    )
    losses = draw(
        st.lists(st.sampled_from([0.0, 1.0]), min_size=n, max_size=n)
    )
    return np.array(signals, dtype=float), np.array(losses, dtype=float)


class TestNeverCrashesOrReturnsNonsense:
    @settings(
        max_examples=200,
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,
    )
    @given(
        data=signal_loss_arrays(min_size=1, max_size=200),
        alpha=st.floats(min_value=0.001, max_value=0.999, allow_nan=False),
        min_n_act=st.integers(min_value=1, max_value=20),
    )
    def test_no_crash_and_sensible_output(self, data, alpha, min_n_act) -> None:
        signals, losses = data
        result = crc.select_threshold(signals, losses, alpha=alpha, min_n_act=min_n_act)

        if result.achieved:
            # Threshold must be one of the observed signals (candidates are
            # drawn exactly from np.unique(signals)) and therefore within range.
            assert signals.min() <= result.threshold <= signals.max()
            assert result.n_act >= min_n_act
            assert result.n_act >= 1
            assert 0.0 <= result.empirical_risk <= 1.0
            assert not math.isnan(result.corrected_risk)
            assert not math.isinf(result.corrected_risk)
        else:
            assert result.threshold == math.inf
            assert result.n_act == 0
            assert math.isnan(result.empirical_risk)
            assert math.isnan(result.corrected_risk)


class TestCorrectedRiskNeverExceedsAlpha:
    """The by-construction invariant: select_threshold only reports
    achieved=True for a threshold whose corrected risk is <= alpha. This
    should hold for every possible input by construction -- if it doesn't,
    the selection loop itself is broken, independent of any statistical
    question about real-world coverage."""

    @settings(max_examples=300, deadline=None)
    @given(
        data=signal_loss_arrays(min_size=1, max_size=150),
        alpha=st.floats(min_value=0.001, max_value=0.999, allow_nan=False),
        min_n_act=st.integers(min_value=1, max_value=15),
    )
    def test_achieved_implies_corrected_risk_within_alpha(
        self, data, alpha, min_n_act
    ) -> None:
        signals, losses = data
        result = crc.select_threshold(signals, losses, alpha=alpha, min_n_act=min_n_act)
        if result.achieved:
            assert result.corrected_risk <= alpha + 1e-9

    @settings(max_examples=300, deadline=None)
    @given(
        data=signal_loss_arrays(min_size=1, max_size=150),
        alpha=st.floats(min_value=0.001, max_value=0.999, allow_nan=False),
    )
    def test_largest_passing_grid_candidate_is_selected(self, data, alpha) -> None:
        """The method searches a small pre-specified grid of candidate
        act-set sizes (ascending n_act == descending lambda), not every
        real-valued threshold -- re-deriving the exact grid it should have
        used (from signals and n alone, ignoring losses, exactly as
        select_threshold does internally) and checking that the selected
        threshold is the one with the LARGEST n_act among all candidates
        whose UCB passes, not merely *a* passing candidate.

        This is the regression test for a real bug: UCB is not monotone in
        n_act (more zero/low-error data tightens the Clopper-Pearson bound,
        but each additional lower-signal point also risks adding an error
        that loosens it), so a candidate can pass, then fail, then pass
        again as n_act grows. An earlier version of select_threshold
        returned on the *first* passing candidate in ascending order --
        arithmetically valid (any grid point covered by the union bound is
        individually safe) but needlessly conservative, contradicting the
        documented design intent ("select the smallest lambda / largest
        act set whose bound is <= alpha") and escalating far more cases to
        a human than necessary. This test's reference implementation scans
        the *entire* grid and keeps the largest-n_act passing candidate,
        matching what select_threshold is actually supposed to do.

        The grid construction (candidate act-set sizes, the delta = alpha/m
        split) is deliberately mirrored from ``select_threshold`` -- that
        part is an arbitrary, documented tuning choice (see
        ``core.risk_control.N_GRID_POINTS``), not a fact derivable from
        elsewhere, so there is no independent source to check it against.
        What *is* independently verified is the per-candidate UCB value:
        this test calls ``_independent_clopper_pearson_ucb`` (bisection on
        the binomial CDF) instead of duplicating production's
        ``scipy.stats.beta.ppf`` call, so a parameterization bug in that
        call would surface here rather than being silently mirrored."""
        signals, losses = data
        result = crc.select_threshold(signals, losses, alpha=alpha, min_n_act=1)

        n = len(signals)
        candidate_n_acts = np.unique(
            np.round(np.geomspace(1, n, min(N_GRID_POINTS, n))).astype(int)
        )
        m = len(candidate_n_acts)
        delta = alpha / m
        order = np.argsort(-signals, kind="stable")
        sorted_signals = signals[order]

        best_lam = None
        for n_act_target in candidate_n_acts:
            lam = float(sorted_signals[n_act_target - 1])
            act_mask = signals >= lam
            n_act = int(act_mask.sum())
            k_act = int(losses[act_mask].sum())
            ucb = _independent_clopper_pearson_ucb(k_act, n_act, delta)
            if ucb <= alpha:
                best_lam = lam  # ascending n_act -> last passing is the largest

        if best_lam is not None:
            assert result.achieved
            assert result.threshold == pytest.approx(best_lam)
        else:
            assert not result.achieved


class TestStatisticalCoverageAcrossGeneratedProcesses:
    """Lighter-weight Monte Carlo coverage check, varying the
    data-generating process itself via hypothesis (not just the fixed
    scenarios hand-picked in tests/coverage_validation/synthetic/).

    CRC's guarantee (Theorem 2.1: ``E[L_{n+1}(lambda_hat)] <= alpha``) is a
    *marginal* statement -- an expectation over the random draw of the
    calibration set. It does **not** promise that every individual
    calibration draw yields a threshold whose true population risk is
    <= alpha; a single draw can land on a threshold that happens to be too
    permissive, exactly as an unlucky sample mean can land on either side
    of a population mean. A first version of this test drew ONE
    calibration set per hypothesis example and checked its held-out risk
    directly against alpha -- that failed reliably (e.g. n_calibration=250,
    alpha=0.2, seed=1 gave a threshold with true risk ~0.247), which
    turned out to be exactly this expected single-draw variance, not a bug:
    a 300-trial Monte Carlo of that exact scenario gives a mean true risk
    of 0.189 (below the 0.2 target, honest), even though 40% of individual
    trials exceed 0.2. The correct property to check is therefore the
    *pooled* rate across repeated calibration draws for a given scenario,
    which is what this test does: for each hypothesis-drawn
    (n_calibration, alpha) scenario, repeat the calibrate-then-test draw
    ``N_REPEATS`` times, pool the held-out wrong/acted counts across all
    repeats, and run a single one-sided binomial test on the pooled counts
    at a lenient significance level -- this tests the actual marginal
    guarantee instead of a single sample's variance.
    """

    N_REPEATS = 25

    @settings(
        max_examples=8,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )
    @given(
        n_calibration=st.integers(min_value=250, max_value=1500),
        alpha=st.sampled_from([0.05, 0.1, 0.2]),
        base_seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def test_pooled_coverage_not_significantly_worse_than_alpha(
        self, n_calibration, alpha, base_seed
    ) -> None:
        from deferguard.core.calibrator import Calibrator
        from deferguard.core.decision import CalibrationExample
        from deferguard.core.validation import InsufficientCalibrationDataError

        pooled_wrong = 0
        pooled_n_act = 0

        for repeat in range(self.N_REPEATS):
            rng = np.random.default_rng((base_seed, repeat))
            true_prob_cal = rng.uniform(0.0, 1.0, n_calibration)
            correct_cal = rng.uniform(0.0, 1.0, n_calibration) < true_prob_cal
            cal_examples = [
                CalibrationExample(signal=float(s), correct=bool(c))
                for s, c in zip(true_prob_cal, correct_cal)
            ]

            calibrator = Calibrator(alpha=alpha)
            try:
                calibrator.fit(cal_examples)
            except InsufficientCalibrationDataError:
                return  # not enough data for this alpha: nothing to check
            if not calibrator.achieved:
                continue  # honestly refused to certify anything on this draw

            n_test = 1000
            true_prob_test = rng.uniform(0.0, 1.0, n_test)
            correct_test = rng.uniform(0.0, 1.0, n_test) < true_prob_test
            act_mask = true_prob_test >= calibrator.threshold
            n_act = int(act_mask.sum())
            if n_act == 0:
                continue

            pooled_wrong += int((~correct_test[act_mask]).sum())
            pooled_n_act += n_act

        if pooled_n_act == 0:
            return  # every repeat either failed to calibrate or acted on nothing

        pvalue = stats.binomtest(
            pooled_wrong, pooled_n_act, alpha, alternative="greater"
        ).pvalue
        assert pvalue >= 0.001, (
            f"Pooled held-out selective error rate {pooled_wrong}/{pooled_n_act} "
            f"across {self.N_REPEATS} repeated calibration draws is significantly "
            f"(p={pvalue:.2e}) worse than the marginal target alpha={alpha} "
            f"for base_seed={base_seed}, n_calibration={n_calibration}."
        )
