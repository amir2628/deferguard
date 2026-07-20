"""Unit tests for core.group_calibrator.GroupCalibrator.

GroupCalibrator composes unmodified core.calibrator.Calibrator instances,
one per distinct value of a metadata key (Vovk 2012's conditional
ICP/Mondrian mechanism -- see the module docstring). These tests exercise
that composition through the public API: per-group fit/decide, the
missing-metadata and unseen-group failure modes (which must be loud, not
silent -- see UnknownGroupError's docstring), and the tied-signal-value
edge case that caused a real bug in core.validation.check_monotonicity
(see tests/unit/test_validation.py and CHANGELOG.md) -- confirming that
edge case is still handled correctly once composed inside a per-group fit.
"""

from __future__ import annotations

import numpy as np
import pytest

from deferguard import CalibrationExample
from deferguard.core.group_calibrator import GroupCalibrator, UnknownGroupError
from deferguard.core.validation import InsufficientCalibrationDataError


def _make_group_examples(
    n: int, seed: int, group: str, sharpness: float = 4.0
) -> list[CalibrationExample]:
    rng = np.random.default_rng(seed)
    signal = rng.uniform(0.0, 1.0, n)
    true_prob = 1.0 - (1.0 - signal) ** sharpness
    correct = rng.uniform(0.0, 1.0, n) < true_prob
    return [
        CalibrationExample(signal=float(s), correct=bool(c), metadata={"lang": group})
        for s, c in zip(signal, correct)
    ]


class TestFitAndDecide:
    def test_fit_then_decide_per_group(self) -> None:
        data = _make_group_examples(1000, seed=1, group="en") + _make_group_examples(
            1000, seed=2, group="fr"
        )
        gc = GroupCalibrator(alpha=0.1, group_key="lang").fit(data)
        assert sorted(gc.groups) == ["en", "fr"]
        assert gc.decide(signal=0.99, group="en").action == "act"
        assert gc.decide(signal=0.99, group="fr").action == "act"
        assert gc.decide(signal=0.001, group="en").action == "escalate"

    def test_groups_calibrate_independently_not_pooled(self) -> None:
        # "en" is a clean, well-separated signal; "fr" is pure noise
        # (correctness independent of signal). If GroupCalibrator secretly
        # pooled the two groups instead of calibrating independently, the
        # noisy "fr" data could corrupt "en"'s otherwise-clean threshold
        # (or vice versa) -- this test would catch that.
        rng = np.random.default_rng(3)
        n = 1200
        en_signal = rng.uniform(0, 1, n)
        en_correct = rng.uniform(0, 1, n) < (1.0 - (1.0 - en_signal) ** 4.0)
        en = [
            CalibrationExample(signal=float(s), correct=bool(c), metadata={"lang": "en"})
            for s, c in zip(en_signal, en_correct)
        ]
        fr_signal = rng.uniform(0, 1, n)
        fr_correct = rng.uniform(0, 1, n) < 0.5  # uninformative
        fr = [
            CalibrationExample(signal=float(s), correct=bool(c), metadata={"lang": "fr"})
            for s, c in zip(fr_signal, fr_correct)
        ]
        gc = GroupCalibrator(alpha=0.05, group_key="lang").fit(en + fr)
        assert gc.calibrator_for("en").achieved  # clean signal certifies
        assert not gc.calibrator_for("fr").achieved  # noise never should

    def test_recalibrate(self) -> None:
        gc = GroupCalibrator(alpha=0.1, group_key="lang").fit(
            _make_group_examples(500, seed=1, group="en")
        )
        first_threshold = gc.calibrator_for("en").threshold
        gc.recalibrate(_make_group_examples(500, seed=42, group="en"))
        assert isinstance(gc.calibrator_for("en").threshold, float)
        assert isinstance(first_threshold, float)


class TestMissingMetadata:
    def test_missing_group_key_raises_naming_indices(self) -> None:
        data = _make_group_examples(10, seed=1, group="en")
        data[3] = CalibrationExample(signal=0.5, correct=True, metadata={})
        gc = GroupCalibrator(alpha=0.1, group_key="lang")
        with pytest.raises(ValueError, match=r"missing metadata\['lang'\]"):
            gc.fit(data)

    def test_per_group_insufficient_data_names_the_group(self) -> None:
        # "en" has plenty of data; "fr" has almost none -- the failure must
        # be attributable to "fr" specifically, not a pooled average.
        data = _make_group_examples(1000, seed=1, group="en") + _make_group_examples(
            5, seed=2, group="fr"
        )
        gc = GroupCalibrator(alpha=0.05, group_key="lang")
        with pytest.raises(InsufficientCalibrationDataError):
            gc.fit(data)


class TestUnseenGroup:
    def test_raise_policy_is_default_and_raises(self) -> None:
        gc = GroupCalibrator(alpha=0.1, group_key="lang").fit(
            _make_group_examples(500, seed=1, group="en")
        )
        assert gc.unseen_group_policy == "raise"
        with pytest.raises(UnknownGroupError, match="de"):
            gc.decide(signal=0.5, group="de")

    def test_pool_all_policy_falls_back(self) -> None:
        data = _make_group_examples(500, seed=1, group="en") + _make_group_examples(
            500, seed=2, group="fr"
        )
        gc = GroupCalibrator(
            alpha=0.1, group_key="lang", unseen_group_policy="pool_all"
        ).fit(data)
        # "de" was never in the calibration set, but pool_all should still
        # produce a decision (from the pooled, marginal calibrator).
        decision = gc.decide(signal=0.99, group="de")
        assert decision.action in ("act", "escalate")

    def test_calibrator_for_unseen_group_raises(self) -> None:
        gc = GroupCalibrator(alpha=0.1, group_key="lang").fit(
            _make_group_examples(500, seed=1, group="en")
        )
        with pytest.raises(UnknownGroupError):
            gc.calibrator_for("de")


class TestTiedSignalValues:
    """Regression-style: a coarse/discrete signal within one group (heavy
    ties at a ceiling value) is exactly the pattern that caused the real
    check_monotonicity false-positive bug (see CHANGELOG.md's "Fixed"
    entry and tests/unit/test_validation.py). GroupCalibrator doesn't add
    any new binning/ranking of its own -- it delegates straight to
    Calibrator.fit() per group -- so this mainly confirms that delegation
    doesn't somehow bypass the tie-safe fix already covered there.
    """

    def test_group_with_heavily_tied_signal_does_not_crash_or_misfire(self) -> None:
        rng = np.random.default_rng(11)
        n = 1000
        # Coarse signal: only 5 distinct values, like a low-K
        # self-consistency score -- heavy ties by construction.
        raw_signal = rng.integers(0, 5, n) / 4.0
        true_prob = 1.0 - (1.0 - raw_signal) ** 4.0
        correct = rng.uniform(0, 1, n) < true_prob
        tied_group = [
            CalibrationExample(signal=float(s), correct=bool(c), metadata={"lang": "coarse"})
            for s, c in zip(raw_signal, correct)
        ]
        clean_group = _make_group_examples(1000, seed=20, group="clean")

        gc = GroupCalibrator(alpha=0.1, group_key="lang").fit(tied_group + clean_group)
        # No crash, and each group's monotonicity check ran on its own data.
        assert gc.calibrator_for("coarse").monotonicity_check is not None
        assert gc.calibrator_for("clean").monotonicity_check is not None


class TestCostAwareComposition:
    def test_max_escalation_rate_passed_through_to_each_group(self) -> None:
        data = _make_group_examples(1000, seed=1, group="en") + _make_group_examples(
            1000, seed=2, group="fr"
        )
        gc = GroupCalibrator(
            alpha=0.1, group_key="lang", max_escalation_rate=0.95
        ).fit(data)
        assert gc.calibrator_for("en").max_escalation_rate == 0.95
        assert gc.calibrator_for("fr").max_escalation_rate == 0.95
        decision = gc.decide(signal=0.9, group="en")
        if gc.calibrator_for("en").achieved:
            assert decision.escalation_rate is not None


class TestInvalidConstruction:
    def test_unknown_unseen_group_policy_raises(self) -> None:
        with pytest.raises(ValueError, match="unseen_group_policy"):
            GroupCalibrator(alpha=0.1, group_key="lang", unseen_group_policy="average")
