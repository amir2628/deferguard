"""Unit tests for core.risk_control.ConformalRiskControl.

Hand-computed cases (see comments) exercise the exact selective CRC
formula documented in ``deferguard.core.risk_control``:

    R_hat_corrected(lambda) = (n_act / (n_act + 1)) * (k_act / n_act)
                               + 1 / (n_act + 1)

against a fixed 5-point calibration set:

    signal:  0.9   0.8   0.7   0.6   0.5
    correct: True  True  True  False False
    loss:    0     0     0     1     1

which gives, at each observed signal used as a candidate threshold:

    lambda=0.9: n_act=1, k_act=0, empirical=0.0,  corrected=1/2   = 0.5
    lambda=0.8: n_act=2, k_act=0, empirical=0.0,  corrected=1/3   ~ 0.3333
    lambda=0.7: n_act=3, k_act=0, empirical=0.0,  corrected=1/4   = 0.25
    lambda=0.6: n_act=4, k_act=1, empirical=0.25, corrected=(4/5)*0.25+1/5 = 0.4
    lambda=0.5: n_act=5, k_act=2, empirical=0.4,  corrected=(5/6)*0.4+1/6 = 0.5
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from deferguard.core.risk_control import ConformalRiskControl, ThresholdResult

SIGNALS = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
CORRECT = np.array([True, True, True, False, False])
LOSSES = (~CORRECT).astype(float)


@pytest.fixture
def crc() -> ConformalRiskControl:
    return ConformalRiskControl()


class TestHandComputedThresholds:
    def test_alpha_0_3_selects_lambda_0_7(self, crc: ConformalRiskControl) -> None:
        # Ascending search: 0.5 -> 0.5 (fail), 0.6 -> 0.4 (fail),
        # 0.7 -> 0.25 (0.25 <= 0.3, pass) -> smallest lambda that qualifies.
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.3)
        assert result.achieved
        assert result.threshold == pytest.approx(0.7)
        assert result.n_act == 3
        assert result.empirical_risk == pytest.approx(0.0)
        assert result.corrected_risk == pytest.approx(0.25)

    def test_alpha_0_4_selects_lambda_0_6(self, crc: ConformalRiskControl) -> None:
        # 0.5 -> 0.5 (fail), 0.6 -> 0.4 (0.4 <= 0.4, pass).
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.4)
        assert result.achieved
        assert result.threshold == pytest.approx(0.6)
        assert result.n_act == 4
        assert result.empirical_risk == pytest.approx(0.25)
        assert result.corrected_risk == pytest.approx(0.4)

    def test_alpha_0_5_selects_lambda_0_5(self, crc: ConformalRiskControl) -> None:
        # Every candidate's corrected risk is <= 0.5; smallest lambda wins.
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.5)
        assert result.achieved
        assert result.threshold == pytest.approx(0.5)
        assert result.n_act == 5
        assert result.corrected_risk == pytest.approx(0.5)

    def test_alpha_0_2_is_unachievable(self, crc: ConformalRiskControl) -> None:
        # Minimum corrected risk across all candidates is 0.25 (at lambda=0.7);
        # no threshold can certify alpha=0.2 from this calibration set.
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.2)
        assert not result.achieved
        assert result.threshold == math.inf
        assert result.n_act == 0
        assert math.isnan(result.empirical_risk)
        assert math.isnan(result.corrected_risk)

    def test_returns_threshold_result(self, crc: ConformalRiskControl) -> None:
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.3)
        assert isinstance(result, ThresholdResult)


class TestMinNActGuard:
    def test_min_n_act_excludes_low_support_thresholds(
        self, crc: ConformalRiskControl
    ) -> None:
        # Without a floor, alpha=0.4 would pick lambda=0.7 (n_act=3,
        # corrected=0.25 <= 0.4). Requiring min_n_act=4 must skip that
        # candidate and fall through to lambda=0.6 (n_act=4, corrected=0.4).
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.4, min_n_act=4)
        assert result.achieved
        assert result.threshold == pytest.approx(0.6)
        assert result.n_act == 4

    def test_min_n_act_larger_than_n_yields_unachieved(
        self, crc: ConformalRiskControl
    ) -> None:
        result = crc.select_threshold(SIGNALS, LOSSES, alpha=0.9, min_n_act=10)
        assert not result.achieved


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


class TestMonotoneDegenerateCases:
    def test_all_correct_gives_lowest_achievable_risk_at_full_set(
        self, crc: ConformalRiskControl
    ) -> None:
        signals = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        losses = np.zeros(5)
        # corrected risk at lambda=0.5 (n_act=5, k=0) = 0 + 1/6 = 0.1666...
        result = crc.select_threshold(signals, losses, alpha=0.2)
        assert result.achieved
        assert result.threshold == pytest.approx(0.5)
        assert result.n_act == 5
        assert result.corrected_risk == pytest.approx(1 / 6)

    def test_all_wrong_never_achieves_small_alpha(
        self, crc: ConformalRiskControl
    ) -> None:
        signals = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        losses = np.ones(5)
        result = crc.select_threshold(signals, losses, alpha=0.3)
        assert not result.achieved

    def test_single_example_correct(self, crc: ConformalRiskControl) -> None:
        # n_act=1, k=0 -> corrected = 0 * (1/2) + 1/2 = 0.5.
        result = crc.select_threshold(
            np.array([0.9]), np.array([0.0]), alpha=0.5
        )
        assert result.achieved
        assert result.corrected_risk == pytest.approx(0.5)

    def test_single_example_alpha_below_half_is_unachievable(
        self, crc: ConformalRiskControl
    ) -> None:
        result = crc.select_threshold(
            np.array([0.9]), np.array([0.0]), alpha=0.49
        )
        assert not result.achieved
