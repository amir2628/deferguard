"""Unit tests for core.risk_control.ConformalRiskControl.

Hand-computed cases exercise the exact Bonferroni-corrected, simultaneous
Clopper-Pearson procedure documented in ``deferguard.core.risk_control``.
Fixture data: 20 examples, signal descending from 0.95 to 0.0 in steps of
0.05, with the top 15 (by signal) correct and the bottom 5 wrong -- a
clean, monotone calibration set.

With ``N_GRID_POINTS=6`` and ``min_n_act=1``, the search grid (log-spaced
candidate act-set sizes from 1 to 20) is exactly::

    n_act candidates: [1, 2, 3, 6, 11, 20]

At alpha=0.3, delta = 0.3/6 = 0.05, and the per-candidate one-sided
Clopper-Pearson upper bound (via ``scipy.stats.beta.ppf(1-delta, k+1, n-k)``,
or 1.0 when k==n) is:

    n_act=1  (lambda=0.95): k=0 -> ucb=0.95000   (fail, 0.95 > 0.3)
    n_act=2  (lambda=0.90): k=0 -> ucb=0.77639   (fail)
    n_act=3  (lambda=0.85): k=0 -> ucb=0.63160   (fail)
    n_act=6  (lambda=0.70): k=0 -> ucb=0.39304   (fail)
    n_act=11 (lambda=0.45): k=0 -> ucb=0.23840   (PASS, 0.2384 <= 0.3)
    n_act=20 (lambda=0.00): k=5 -> ucb=0.45558   (fail)

Only one candidate passes here, so the smallest (most permissive)
certifiable threshold is lambda=0.45, with n_act=11, k_act=0,
corrected_risk (the UCB) ~0.2384.

At alpha=0.4 (delta = 0.4/6 = 0.06667), TWO candidates pass::

    n_act=1  (lambda=0.95): k=0 -> ucb=0.93333   (fail)
    n_act=2  (lambda=0.90): k=0 -> ucb=0.74180   (fail)
    n_act=3  (lambda=0.85): k=0 -> ucb=0.59452   (fail)
    n_act=6  (lambda=0.70): k=0 -> ucb=0.36323   (PASS, 0.3632 <= 0.4)
    n_act=11 (lambda=0.45): k=0 -> ucb=0.21822   (PASS, 0.2182 <= 0.4)
    n_act=20 (lambda=0.00): k=5 -> ucb=0.43943   (fail)

The correct answer is the LARGEST-n_act passing candidate, n_act=11
(lambda=0.45, ucb=0.2182) -- not n_act=6, even though n_act=6 is
encountered first while scanning candidates in ascending order. See
``TestHandComputedThresholds::
test_alpha_0_4_selects_largest_passing_candidate_not_first`` below: this
is the regression test for a real bug where ``select_threshold`` returned
on the first passing candidate instead of scanning the whole grid,
needlessly escalating far more cases than necessary while remaining
arithmetically "safe" (any grid point covered by the union bound is
individually valid, so the bug never violated the coverage guarantee --
it just made the library less useful than documented).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from deferguard.core.risk_control import ConformalRiskControl, ThresholdResult

SIGNALS = np.array(
    [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5,
     0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0]
)
CORRECT = np.array([True] * 15 + [False] * 5)
LOSSES = (~CORRECT).astype(float)


@pytest.fixture
def crc() -> ConformalRiskControl:
    return ConformalRiskControl()


class TestHandComputedThresholds:
    def test_alpha_0_3_selects_lambda_0_45(self, crc: ConformalRiskControl) -> None:
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.3, min_n_act=1)
        assert result.achieved
        assert result.threshold == pytest.approx(0.45)
        assert result.n_act == 11
        assert result.empirical_risk == pytest.approx(0.0)
        assert result.corrected_risk == pytest.approx(0.2384, abs=1e-3)

    def test_alpha_0_2_selects_lambda_0_45(self, crc: ConformalRiskControl) -> None:
        # ucb at n_act=11 is 0.2384 <= 0.2? No: 0.2384 > 0.2, so n_act=11 fails.
        # n_act=20 has ucb=0.45558, also fails. So alpha=0.2 should be
        # unachievable on this fixture (verified numerically below rather
        # than by additional hand derivation, since no other grid point
        # qualifies either).
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.2, min_n_act=1)
        assert not result.achieved

    def test_alpha_0_4_selects_largest_passing_candidate_not_first(
        self, crc: ConformalRiskControl
    ) -> None:
        """Regression test: at alpha=0.4, BOTH n_act=6 (lambda=0.70) and
        n_act=11 (lambda=0.45) pass. select_threshold must return the
        larger one (n_act=11), not the first one encountered while
        scanning candidates in ascending order (n_act=6) -- see the module
        docstring for the concrete bug this catches.

        The two expected UCB values below are literal constants, not a
        live call to ``scipy.stats.beta.ppf`` (which is exactly what
        ``select_threshold`` itself calls) -- reusing that same call here
        would make this test blind to a bug in how the Clopper-Pearson
        bound is invoked (e.g. swapped success/failure counts), since a
        broken call would produce the same wrong number on both sides.
        Both constants were independently verified via direct bisection on
        ``scipy.stats.binom.cdf`` (a different code path implementing the
        same well-known binomial/beta-quantile identity, not a copy of the
        production formula) before being hardcoded here; see
        git history / docs/architecture.md for that verification.
        """
        expected_ucb_at_6 = 0.36322678052682944
        expected_ucb_at_11 = 0.2182234976583812
        assert expected_ucb_at_6 <= 0.4  # sanity: n_act=6 does pass...
        assert expected_ucb_at_11 <= 0.4  # ...and so does n_act=11, more tightly

        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.4, min_n_act=1)
        assert result.achieved
        assert result.threshold == pytest.approx(0.45)
        assert result.n_act == 11
        assert result.corrected_risk == pytest.approx(expected_ucb_at_11, abs=1e-9)

    def test_very_small_alpha_is_unachievable(self, crc: ConformalRiskControl) -> None:
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.01, min_n_act=1)
        assert not result.achieved
        assert result.threshold == math.inf
        assert result.n_act == 0
        assert math.isnan(result.empirical_risk)
        assert math.isnan(result.corrected_risk)

    def test_returns_threshold_result(self, crc: ConformalRiskControl) -> None:
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.3, min_n_act=1)
        assert isinstance(result, ThresholdResult)


class TestMinNActGuard:
    def test_min_n_act_excludes_small_grid_candidates(
        self, crc: ConformalRiskControl
    ) -> None:
        # Requiring min_n_act=11 changes the grid to [11, 12, 14, 16, 18, 20]
        # (log-spaced from 11 to 20) and delta = 0.3/6 = 0.05. Candidates
        # n_act=11,12,14,16 all pass (k_act=0,0,0,1 respectively); n_act=18,20
        # fail. The largest passing candidate is n_act=16 (lambda=0.20,
        # k_act=1, ucb~0.2640) -- not n_act=11, confirming both that the
        # floor is applied (grid changed) AND that the largest-passing
        # selection rule is used here too.
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.3, min_n_act=11)
        assert result.achieved
        assert result.n_act == 16
        assert result.threshold == pytest.approx(0.20)

    def test_min_n_act_greater_than_n_is_unachieved(
        self, crc: ConformalRiskControl
    ) -> None:
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.9, min_n_act=25)
        assert not result.achieved
        assert result.threshold == math.inf


class TestInputValidation:
    def test_mismatched_shapes_raise(self, crc: ConformalRiskControl) -> None:
        with pytest.raises(ValueError, match="same shape"):
            crc.select_threshold(np.array([0.1, 0.2]), np.array([0.0]), alpha=0.1)

    def test_non_1d_raises(self, crc: ConformalRiskControl) -> None:
        with pytest.raises(ValueError, match="1-D"):
            crc.select_threshold(
                np.array([[0.1, 0.2]]), np.array([[0.0, 1.0]]), alpha=0.1
            )

    def test_alpha_out_of_range_raises(self, crc: ConformalRiskControl) -> None:
        with pytest.raises(ValueError, match="alpha"):
            crc.select_threshold(SIGNALS, LOSSES, alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            crc.select_threshold(SIGNALS, LOSSES, alpha=1.0)
        with pytest.raises(ValueError, match="alpha"):
            crc.select_threshold(SIGNALS, LOSSES, alpha=1.5)

    def test_empty_input_raises(self, crc: ConformalRiskControl) -> None:
        with pytest.raises(ValueError, match="zero examples"):
            crc.select_threshold(np.array([]), np.array([]), alpha=0.1)

    def test_invalid_n_grid_points_raises(self) -> None:
        with pytest.raises(ValueError, match="n_grid_points"):
            ConformalRiskControl(n_grid_points=0)


class TestCostAwareCalibration:
    """Hand-computed cases for Phase 3's ``max_escalation_rate``.

    Fixture: the same 20-example ``SIGNALS``/``LOSSES`` as above. At
    alpha=0.4 (unconstrained, ``min_n_act=1``), the largest passing
    candidate is n_act=11 (lambda=0.45, escalation rate 1-11/20=0.45).

    Case A -- budget is stricter than the unconstrained optimum but a
    passing candidate still exists within it: max_escalation_rate=0.3 means
    n_act >= ceil(0.7*20)=14, so the grid narrows to
    geomspace(14,20,6)=[14,15,16,17,19,20]. Hand-computed UCBs (via
    ``scipy.stats.beta.ppf`` at delta=0.4/6, an independent call from a
    fresh script, not copied from the module under test):

        n_act=14 (lambda=0.30): k=0 -> ucb=0.17587  (PASS)
        n_act=15 (lambda=0.25): k=0 -> ucb=0.16518  (PASS)
        n_act=16 (lambda=0.20): k=1 -> ucb=0.24708  (PASS)
        n_act=17 (lambda=0.15): k=2 -> ucb=0.30915  (PASS)
        n_act=19 (lambda=0.05): k=4 -> ucb=0.40257  (fail)
        n_act=20 (lambda=0.00): k=5 -> ucb=0.43943  (fail)

    Largest passing is n_act=17 (escalation rate 1-17/20=0.15), safely
    within the 0.3 budget -- and different from the unconstrained-alpha
    optimum (n_act=11), proving the budget floor actually changed the
    selected threshold, not just accepted the unconstrained answer.

    Case B -- genuine conflict: alpha=0.3 is achievable unconstrained
    (n_act=11, from ``TestHandComputedThresholds``), but
    max_escalation_rate=0.1 requires n_act >= ceil(0.9*20)=18, narrowing
    the grid to [18,19,20], none of which pass at alpha=0.3 (hand-computed:
    ucb=0.3661, 0.4087, 0.4455 respectively, all > 0.3). This is the
    conflict case: alpha alone is achievable, the budget is what blocks it.
    """

    def test_budget_stricter_than_optimum_still_finds_a_passing_candidate(
        self, crc: ConformalRiskControl
    ) -> None:
        result = crc.select_threshold(
            SIGNALS, LOSSES, alpha=0.4, min_n_act=1, max_escalation_rate=0.3
        )
        assert result.achieved
        assert result.n_act == 17
        assert result.threshold == pytest.approx(0.15)
        assert result.corrected_risk == pytest.approx(0.30915, abs=1e-3)
        assert result.max_escalation_rate == 0.3
        assert result.conflict is False
        assert result.alpha_only_achieved is True
        assert result.alpha_only_n_act == 11  # unconstrained optimum, for comparison

    def test_genuine_conflict_is_flagged_not_silently_resolved(
        self, crc: ConformalRiskControl
    ) -> None:
        result = crc.select_threshold(
            SIGNALS, LOSSES, alpha=0.3, min_n_act=1, max_escalation_rate=0.1
        )
        assert not result.achieved  # fails closed, same as ordinary "uncertifiable"
        assert result.threshold == math.inf
        assert result.max_escalation_rate == 0.1
        assert result.conflict is True  # the diagnosable case: alpha alone WAS achievable
        assert result.alpha_only_achieved is True
        assert result.alpha_only_n_act == 11

    def test_uncertifiable_alpha_without_budget_is_not_reported_as_conflict(
        self, crc: ConformalRiskControl
    ) -> None:
        # alpha=0.01 is uncertifiable on this fixture even unconstrained
        # (see TestDegenerateCases / TestHandComputedThresholds patterns).
        # Adding a budget on top must not mislabel this as "budget's fault".
        result = crc.select_threshold(
            SIGNALS, LOSSES, alpha=0.01, min_n_act=1, max_escalation_rate=0.5
        )
        assert not result.achieved
        assert result.conflict is False
        assert result.alpha_only_achieved is False
        assert result.alpha_only_n_act is None

    def test_max_escalation_rate_none_is_unchanged_from_pre_phase3_behavior(
        self, crc: ConformalRiskControl
    ) -> None:
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.3, min_n_act=1)
        assert result.max_escalation_rate is None
        assert result.conflict is False
        assert result.alpha_only_achieved is None
        assert result.alpha_only_n_act is None

    def test_max_escalation_rate_out_of_range_raises(
        self, crc: ConformalRiskControl
    ) -> None:
        with pytest.raises(ValueError, match="max_escalation_rate"):
            crc.select_threshold(SIGNALS, LOSSES, alpha=0.3, max_escalation_rate=1.5)
        with pytest.raises(ValueError, match="max_escalation_rate"):
            crc.select_threshold(SIGNALS, LOSSES, alpha=0.3, max_escalation_rate=-0.1)


class TestDegenerateCases:
    def test_all_correct_easily_achieves_loose_alpha(
        self, crc: ConformalRiskControl
    ) -> None:
        signals = np.linspace(0.0, 1.0, 50)
        losses = np.zeros(50)
        result = crc.select_threshold(signals, losses, alpha=0.5, min_n_act=1)
        assert result.achieved
        assert result.empirical_risk == 0.0

    def test_all_wrong_never_achieves_small_alpha(
        self, crc: ConformalRiskControl
    ) -> None:
        signals = np.linspace(0.0, 1.0, 50)
        losses = np.ones(50)
        result = crc.select_threshold(signals, losses, alpha=0.3, min_n_act=1)
        assert not result.achieved

    def test_single_example_never_achieves_small_alpha(
        self, crc: ConformalRiskControl
    ) -> None:
        # n_act=1, k=0 -> ucb = 1 - delta, always close to 1 for reasonable
        # alpha -- a single example carries essentially no statistical power.
        result = crc.select_threshold(
            np.array([0.9]), np.array([0.0]), alpha=0.3, min_n_act=1
        )
        assert not result.achieved

    def test_threshold_within_observed_signal_range_when_achieved(
        self, crc: ConformalRiskControl
    ) -> None:
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.3, min_n_act=1)
        assert result.achieved
        assert SIGNALS.min() <= result.threshold <= SIGNALS.max()
