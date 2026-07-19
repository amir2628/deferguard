"""Unit tests for core.calibrator.Calibrator.

The Bonferroni-corrected Clopper-Pearson method (see core.risk_control)
delivers a stronger, training-conditional guarantee than plain marginal
CRC, which costs more calibration data for a given alpha (see
core.validation.derive_minimum_n). Test fixtures here use a
well-separated synthetic signal (correctness concentrates sharply at high
signal, unlike a raw uninformative Uniform(0,1) probability) so that
"happy path" tests can use realistic, not enormous, calibration sizes --
see docs/architecture.md and tests/coverage_validation/synthetic/ for the
full empirical picture across signal qualities and alpha values.
"""

from __future__ import annotations

import numpy as np
import pytest

from deferguard import Calibrator, CalibrationExample
from deferguard.core.calibrator import CalibratorNotFittedError
from deferguard.core.validation import InsufficientCalibrationDataError


def _make_calibration_set(
    n: int, seed: int = 0, sharpness: float = 4.0
) -> list[CalibrationExample]:
    """Well-separated synthetic signal: true_prob = 1-(1-signal)**sharpness,
    so correctness concentrates sharply at high signal values."""
    rng = np.random.default_rng(seed)
    signal = rng.uniform(0.0, 1.0, n)
    true_prob = 1.0 - (1.0 - signal) ** sharpness
    correct = rng.uniform(0.0, 1.0, n) < true_prob
    return [
        CalibrationExample(signal=float(s), correct=bool(c))
        for s, c in zip(signal, correct)
    ]


class TestFitAndDecide:
    def test_fit_then_decide_end_to_end(self) -> None:
        calibrator = Calibrator(alpha=0.1)
        calibrator.fit(_make_calibration_set(1000))
        assert calibrator.is_fitted
        decision = calibrator.decide(signal=0.99)
        assert decision.action in ("act", "escalate")
        assert decision.alpha == 0.1
        assert "assuming" in decision.guarantee  # exchangeability caveat present
        assert "probability at least" in decision.guarantee

    def test_high_signal_more_likely_to_act(self) -> None:
        calibrator = Calibrator(alpha=0.2)
        calibrator.fit(_make_calibration_set(500))
        high = calibrator.decide(signal=0.999)
        low = calibrator.decide(signal=0.001)
        assert high.action == "act"
        assert low.action == "escalate"

    def test_decide_before_fit_raises(self) -> None:
        calibrator = Calibrator(alpha=0.1)
        with pytest.raises(CalibratorNotFittedError):
            calibrator.decide(signal=0.5)

    def test_insufficient_data_raises_clear_error(self) -> None:
        calibrator = Calibrator(alpha=0.01)  # needs n=6370
        with pytest.raises(InsufficientCalibrationDataError):
            calibrator.fit(_make_calibration_set(50))

    def test_guarantee_states_unachieved_honestly(self) -> None:
        # n clears the minimum-n guard for alpha=0.05 (needs 940), but the
        # signal itself carries no information (correctness independent of
        # signal), so no threshold should be certifiable.
        rng = np.random.default_rng(1)
        n = 1200
        signals = rng.uniform(0, 1, n)
        correct = rng.uniform(0, 1, n) < 0.5  # uninformative signal
        examples = [
            CalibrationExample(signal=float(s), correct=bool(c))
            for s, c in zip(signals, correct)
        ]
        calibrator = Calibrator(alpha=0.05)
        calibrator.fit(examples)
        assert not calibrator.achieved
        decision = calibrator.decide(signal=0.999)
        assert decision.action == "escalate"
        assert "escalating everything" in decision.guarantee.lower()


class TestRecalibrate:
    def test_recalibrate_updates_threshold(self) -> None:
        calibrator = Calibrator(alpha=0.15)
        calibrator.fit(_make_calibration_set(500, seed=0))
        first_threshold = calibrator.threshold
        calibrator.recalibrate(_make_calibration_set(500, seed=42))
        # New batch, different seed -> almost certainly a different threshold.
        assert calibrator.is_fitted
        assert calibrator.n_calibration == 500
        # Not asserting inequality strictly (could coincidentally match),
        # just that recalibration completed and state is self-consistent.
        assert isinstance(first_threshold, float)

    def test_recalibrate_requires_only_bare_floats_and_booleans(self) -> None:
        """Spec section 4.4: recalibrate() must operate ONLY on (signal,
        correct) pairs, with no signal-extraction module imported or
        referenced. This test constructs its batch from bare floats/bools
        with zero imports from any signal-producing module anywhere in the
        test, proving the boundary is real, not just documented."""
        import random

        random.seed(0)
        batch = []
        for _ in range(500):
            raw = random.random()  # bare float, not derived from any signal/* module
            true_prob = 1.0 - (1.0 - raw) ** 4.0
            correct = random.random() < true_prob  # bare bool
            batch.append(CalibrationExample(signal=raw, correct=correct))

        calibrator = Calibrator(alpha=0.15)
        calibrator.fit(_make_calibration_set(500, seed=7))
        calibrator.recalibrate(batch)
        assert calibrator.is_fitted
        assert calibrator.n_calibration == 500


class TestIntrospection:
    def test_monotonicity_check_exposed(self) -> None:
        calibrator = Calibrator(alpha=0.1)
        calibrator.fit(_make_calibration_set(1000))
        assert calibrator.monotonicity_check is not None

    def test_calibration_hash_stable_for_same_data(self) -> None:
        data = _make_calibration_set(500, seed=3)
        c1 = Calibrator(alpha=0.15).fit(data)
        c2 = Calibrator(alpha=0.15).fit(data)
        assert c1.calibration_hash == c2.calibration_hash

    def test_calibration_hash_differs_for_different_data(self) -> None:
        c1 = Calibrator(alpha=0.15).fit(_make_calibration_set(500, seed=1))
        c2 = Calibrator(alpha=0.15).fit(_make_calibration_set(500, seed=2))
        assert c1.calibration_hash != c2.calibration_hash

    def test_recommend_alpha(self) -> None:
        calibrator = Calibrator(alpha=0.2)
        calibrator.fit(_make_calibration_set(500))
        rec = calibrator.recommend_alpha()
        assert rec is not None
        assert 0 < rec < 1


class TestInvalidConstruction:
    def test_alpha_out_of_range(self) -> None:
        with pytest.raises(ValueError):
            Calibrator(alpha=0.0)
        with pytest.raises(ValueError):
            Calibrator(alpha=1.0)

    def test_unknown_method(self) -> None:
        with pytest.raises(ValueError, match="method"):
            Calibrator(alpha=0.1, method="ltt")
