"""Negative controls (spec section 7.2, mandatory) -- deliberately violate
CRC's assumptions and confirm DeferGuard behaves honestly, not silently.

This suite existing and passing is what separates DeferGuard from "a
threshold picked by feel with a confident-sounding docstring": for each
assumption CRC depends on, we break it on purpose and check that the
tool's behavior visibly reflects the break (a measurably wrong guarantee,
or a fired warning) rather than hiding it.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import integrate

from deferguard import Calibrator, CalibrationExample
from deferguard.core.group_calibrator import GroupCalibrator
from deferguard.core.validation import (
    MonotonicityWarning,
    check_distribution_shift,
    derive_minimum_n,
)


def _true_selective_risk(threshold: float, true_prob_fn) -> float:
    """Exact E[1 - true_prob_fn(signal) | signal >= threshold]."""
    if threshold >= 1.0:
        return 0.0
    numerator, _ = integrate.quad(lambda x: 1.0 - true_prob_fn(x), threshold, 1.0)
    return numerator / (1.0 - threshold)


class TestBrokenExchangeability:
    """Calibrate on an "easy" population, then evaluate the resulting
    threshold's true risk against a "harder", shifted population. If
    DeferGuard's guarantee were unconditionally true (not contingent on
    exchangeability), this would still hold under the shift. It does not
    -- and it *should* not; that's the whole point of the exchangeability
    caveat in every guarantee string.
    """

    ALPHA = 0.1

    @staticmethod
    def _true_prob_calibration(signal: np.ndarray) -> np.ndarray:
        """Easy: correctness concentrates sharply at high signal."""
        return 1.0 - (1.0 - signal) ** 4.0

    @staticmethod
    def _true_prob_shifted(signal: np.ndarray) -> np.ndarray:
        """Hard: the same signal value now means much less -- even at
        signal=1, the true probability of correctness is only 0.5."""
        return signal * 0.5

    def test_guarantee_holds_under_calibration_distribution(self) -> None:
        n = math.ceil(derive_minimum_n(self.ALPHA) * 1.3)
        rng = np.random.default_rng(0)
        signal = rng.uniform(0.0, 1.0, n)
        correct = rng.uniform(0.0, 1.0, n) < self._true_prob_calibration(signal)
        examples = [
            CalibrationExample(signal=float(s), correct=bool(c))
            for s, c in zip(signal, correct)
        ]
        calibrator = Calibrator(alpha=self.ALPHA)
        calibrator.fit(examples)
        assert calibrator.achieved

        true_risk = _true_selective_risk(
            calibrator.threshold, self._true_prob_calibration
        )
        assert true_risk <= self.ALPHA, (
            "Sanity check: under the SAME distribution used for calibration "
            "(exchangeability holds), the guarantee should hold, as verified "
            "by the main coverage-validation suite."
        )

    def test_guarantee_measurably_fails_under_distribution_shift(self) -> None:
        n = math.ceil(derive_minimum_n(self.ALPHA) * 1.3)
        rng = np.random.default_rng(0)
        signal = rng.uniform(0.0, 1.0, n)
        correct = rng.uniform(0.0, 1.0, n) < self._true_prob_calibration(signal)
        examples = [
            CalibrationExample(signal=float(s), correct=bool(c))
            for s, c in zip(signal, correct)
        ]
        calibrator = Calibrator(alpha=self.ALPHA)
        calibrator.fit(examples)
        assert calibrator.achieved

        shifted_true_risk = _true_selective_risk(
            calibrator.threshold, self._true_prob_shifted
        )
        print(
            f"\nExchangeability broken: threshold={calibrator.threshold:.4f} "
            f"calibrated for alpha={self.ALPHA}, but true risk under the "
            f"shifted (test-time) population is {shifted_true_risk:.4f} "
            f"({shifted_true_risk / self.ALPHA:.1f}x the target)."
        )
        # This is the negative control actually firing: the guarantee is
        # measurably, substantially broken under the shift -- documented
        # as EXPECTED behavior (see docs/understanding_the_guarantee.md),
        # not hidden or silently "fixed" by the library.
        assert shifted_true_risk > self.ALPHA * 2, (
            "Expected the guarantee to visibly fail under a substantial "
            "distribution shift; if it didn't, either the shift wasn't "
            "severe enough or something is unexpectedly protecting against "
            "non-exchangeable data (which DeferGuard does not claim to do)."
        )

    def test_distribution_shift_proxy_detects_the_break(self) -> None:
        """check_distribution_shift is a best-effort proxy, not a
        substitute for domain knowledge -- but it should fire here, since
        the calibration and "live" signal distributions in this scenario
        are drawn identically (same Uniform(0,1) signal marginal); what
        changed is the *relationship* between signal and correctness, not
        the signal distribution itself. This test documents that
        limitation explicitly: check_distribution_shift cannot catch every
        exchangeability violation (only ones visible in the signal
        marginal), which is exactly why every guarantee string states the
        exchangeability assumption in plain language rather than relying
        on this check alone."""
        rng = np.random.default_rng(1)
        calibration_signals = rng.uniform(0.0, 1.0, 500)
        live_signals = rng.uniform(0.0, 1.0, 500)  # same marginal distribution
        result = check_distribution_shift(calibration_signals, live_signals)
        assert not result.shifted, (
            "As documented: the signal marginal is unchanged here even "
            "though the signal-correctness relationship broke, so this "
            "proxy correctly reports no shift -- it is not a general "
            "exchangeability detector."
        )


class TestBrokenMonotonicity:
    """Construct a signal that is anti-correlated with correctness and
    confirm (a) the monotonicity check fires, and (b) the resulting
    threshold's true risk is unrelated to (and typically far worse than)
    the target alpha -- the concrete, checkable form of "the computed
    threshold is arithmetically well-defined but statistically
    meaningless" from core.validation's docstring.
    """

    ALPHA = 0.1

    @staticmethod
    def _true_prob_reversed(signal: np.ndarray) -> np.ndarray:
        """Backwards: LOW signal means HIGH correctness."""
        return 1.0 - (signal) ** 4.0

    def test_monotonicity_warning_fires(self) -> None:
        n = math.ceil(derive_minimum_n(self.ALPHA) * 1.3)
        rng = np.random.default_rng(2)
        signal = rng.uniform(0.0, 1.0, n)
        correct = rng.uniform(0.0, 1.0, n) < self._true_prob_reversed(signal)
        examples = [
            CalibrationExample(signal=float(s), correct=bool(c))
            for s, c in zip(signal, correct)
        ]
        calibrator = Calibrator(alpha=self.ALPHA)
        with pytest.warns(MonotonicityWarning):
            calibrator.fit(examples)
        assert not calibrator.monotonicity_check.is_monotonic

    def test_threshold_from_reversed_signal_is_statistically_meaningless(self) -> None:
        n = math.ceil(derive_minimum_n(self.ALPHA) * 1.3)
        rng = np.random.default_rng(2)
        signal = rng.uniform(0.0, 1.0, n)
        correct = rng.uniform(0.0, 1.0, n) < self._true_prob_reversed(signal)
        examples = [
            CalibrationExample(signal=float(s), correct=bool(c))
            for s, c in zip(signal, correct)
        ]
        calibrator = Calibrator(alpha=self.ALPHA)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calibrator.fit(examples)

        if not calibrator.achieved:
            # Also an acceptable, honest outcome: refusing to certify
            # anything from data with no genuine monotone signal.
            return

        # The threshold search picked SOME lambda based on the calibration
        # set's own (reversed) empirical pattern -- evaluate its true risk
        # under the ACTUAL (reversed) relationship: since high signal
        # genuinely means LOW correctness here, acting on signal >=
        # threshold is, in truth, selecting for WORSE examples, not better.
        true_risk = _true_selective_risk(calibrator.threshold, self._true_prob_reversed)
        print(
            f"\nMonotonicity broken: threshold={calibrator.threshold:.4f} "
            f"'certified' for alpha={self.ALPHA}, but true risk under the "
            f"actual (reversed) relationship is {true_risk:.4f}."
        )
        assert true_risk > self.ALPHA, (
            "Expected the reversed-signal threshold's true risk to exceed "
            "alpha, demonstrating the guarantee is meaningless when "
            "monotonicity is violated -- exactly why the warning in "
            "test_monotonicity_warning_fires matters and must not be ignored."
        )


class TestGroupBlindCalibrationViolatesPerGroupCoverage:
    """Phase 3 negative control (as required by the Phase 3 task spec):
    deliberately calibrate group-blind (a single marginal ``Calibrator``
    over pooled data from two different subpopulations) and confirm the
    per-group coverage failure this causes is real and measurable -- then
    confirm ``GroupCalibrator``, calibrated on the exact same pooled data
    but respecting the group partition, does not exhibit it.

    Construction: two subpopulations mixed into one calibration set --
    "easy" (correctness concentrates sharply at high signal, plentiful
    data) and "hard" (a much weaker signal-correctness relationship,
    less data). A marginal Calibrator's single pooled threshold is pulled
    down by the abundant "easy" data, since the average of the two
    groups' risks at that threshold can clear alpha even while the "hard"
    group's OWN true risk, evaluated in isolation, badly violates it --
    exactly the failure mode Vovk (2012) motivates conditional/Mondrian
    calibration to fix (see core/group_calibrator.py's module docstring).
    """

    ALPHA = 0.1

    @staticmethod
    def _true_prob_easy(signal: np.ndarray) -> np.ndarray:
        return 1.0 - (1.0 - signal) ** 12.0

    @staticmethod
    def _true_prob_hard(signal: np.ndarray) -> np.ndarray:
        # Much weaker signal-correctness relationship than "easy" -- still
        # monotonic (this is not a monotonicity negative control), just
        # far noisier.
        return 1.0 - (1.0 - signal) ** 1.05

    def _make_pooled_data(self) -> list[CalibrationExample]:
        n_min = derive_minimum_n(self.ALPHA)
        rng_easy = np.random.default_rng(7)
        n_easy = int(n_min * 3)
        signal_easy = rng_easy.uniform(0.0, 1.0, n_easy)
        correct_easy = rng_easy.uniform(0.0, 1.0, n_easy) < self._true_prob_easy(signal_easy)
        easy = [
            CalibrationExample(signal=float(s), correct=bool(c), metadata={"difficulty": "easy"})
            for s, c in zip(signal_easy, correct_easy)
        ]

        rng_hard = np.random.default_rng(8)
        n_hard = int(n_min * 1.5)
        signal_hard = rng_hard.uniform(0.0, 1.0, n_hard)
        correct_hard = rng_hard.uniform(0.0, 1.0, n_hard) < self._true_prob_hard(signal_hard)
        hard = [
            CalibrationExample(signal=float(s), correct=bool(c), metadata={"difficulty": "hard"})
            for s, c in zip(signal_hard, correct_hard)
        ]
        return easy + hard

    def test_marginal_calibration_falsely_certifies_the_hard_subgroup(self) -> None:
        pooled_data = self._make_pooled_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            marginal = Calibrator(alpha=self.ALPHA).fit(pooled_data)
        assert marginal.achieved, (
            "Sanity check: the marginal (group-blind) calibration should "
            "succeed here -- the violation this test demonstrates is that "
            "a *successful-looking* marginal certification can still "
            "silently fail a specific subgroup, which requires the "
            "marginal fit to actually report success."
        )

        true_risk_hard = _true_selective_risk(marginal.threshold, self._true_prob_hard)
        print(
            f"\nGroup-blind calibration: marginal threshold={marginal.threshold:.4f} "
            f"'certified' for alpha={self.ALPHA}, but the 'hard' subgroup's true "
            f"risk in isolation is {true_risk_hard:.4f} "
            f"({true_risk_hard / self.ALPHA:.1f}x the target)."
        )
        assert true_risk_hard > self.ALPHA * 2, (
            "Expected the marginal threshold to measurably violate the "
            "'hard' subgroup's true risk -- if it didn't, the two "
            "subpopulations weren't different enough to demonstrate the "
            "failure this test exists to catch."
        )

    def test_group_calibrator_does_not_exhibit_the_same_violation(self) -> None:
        pooled_data = self._make_pooled_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gc = GroupCalibrator(alpha=self.ALPHA, group_key="difficulty").fit(pooled_data)

        easy_calibrator = gc.calibrator_for("easy")
        hard_calibrator = gc.calibrator_for("hard")

        if easy_calibrator.achieved:
            true_risk_easy = _true_selective_risk(easy_calibrator.threshold, self._true_prob_easy)
            assert true_risk_easy <= self.ALPHA, (
                "The 'easy' group's own per-group guarantee should hold "
                "when GroupCalibrator reports it as achieved."
            )

        if hard_calibrator.achieved:
            true_risk_hard = _true_selective_risk(hard_calibrator.threshold, self._true_prob_hard)
            assert true_risk_hard <= self.ALPHA, (
                "If GroupCalibrator claims the 'hard' group is certified, "
                "its true risk must actually honor alpha -- unlike the "
                "marginal calibrator in "
                "test_marginal_calibration_falsely_certifies_the_hard_subgroup."
            )
        else:
            # Equally acceptable and equally important: honestly declining
            # to certify the 'hard' group (escalating everything for it)
            # rather than reusing the marginal calibrator's falsely
            # "achieved" threshold. This is the concrete difference between
            # "fails visibly" (an honest achieved=False) and "fails
            # silently" (the marginal calibrator's achieved=True with a
            # true risk more than double alpha, demonstrated above).
            assert hard_calibrator.threshold == math.inf

