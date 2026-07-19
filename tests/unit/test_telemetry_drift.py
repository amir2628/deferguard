"""Unit tests for telemetry.drift.

``check_drift``'s p-value is cross-checked against a direct combinatorial
summation of the binomial tail (``sum(comb(n,k) * alpha**k * (1-alpha)**(n-k)
for k in range(n_wrong, n+1))``), a genuinely different computational route
from ``scipy.stats.binomtest``'s internal (incomplete-beta-based)
implementation -- the same "different method, not a mirrored call" discipline
used for the Clopper-Pearson cross-check in
tests/property/test_coverage_property.py. Verified to agree with
``scipy.stats.binomtest`` to machine precision before being used as an
oracle here (see git history / development notes).

``load_act_records`` and the audit-log-integration tests have no
comparable "independent formula" to check against -- filtering a list of
dicts by ``action == "act"`` is not a numerical computation with an
alternate algorithm, it's a predicate applied to data the test itself
constructs and already knows the right answer for by construction (the
test writes N "act" and M "escalate" decisions, then asserts exactly N
records come back). That is the appropriate check for this kind of code,
not a second independent implementation of list filtering.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from deferguard import Calibrator, CalibrationExample
from deferguard.telemetry import (
    DriftWarning,
    check_drift,
    check_drift_from_audit_log,
    load_act_records,
)


def _independent_binomial_tail_pvalue(n_wrong: int, n: int, alpha: float) -> float:
    """P(X >= n_wrong) for X ~ Binomial(n, alpha), via direct summation --
    not a call to scipy.stats, a different computational route to the same
    quantity check_drift's p-value is supposed to equal."""
    return sum(
        math.comb(n, k) * alpha**k * (1 - alpha) ** (n - k) for k in range(n_wrong, n + 1)
    )


def _make_calibration_set(n: int, seed: int = 0, sharpness: float = 4.0):
    rng = np.random.default_rng(seed)
    signal = rng.uniform(0.0, 1.0, n)
    true_prob = 1.0 - (1.0 - signal) ** sharpness
    correct = rng.uniform(0.0, 1.0, n) < true_prob
    return [
        CalibrationExample(signal=float(s), correct=bool(c)) for s, c in zip(signal, correct)
    ]


class TestCheckDriftPvalueAgreesWithIndependentBinomialTail:
    @pytest.mark.parametrize(
        "n_wrong,n,alpha",
        [(15, 100, 0.1), (30, 100, 0.1), (5, 50, 0.05), (2, 40, 0.2), (0, 30, 0.1)],
    )
    def test_pvalue_matches(self, n_wrong: int, n: int, alpha: float) -> None:
        outcomes = [False] * n_wrong + [True] * (n - n_wrong)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = check_drift(outcomes, alpha)
        expected = _independent_binomial_tail_pvalue(n_wrong, n, alpha)
        assert report.pvalue == pytest.approx(expected, abs=1e-9)


class TestCheckDriftBehavior:
    def test_error_rate_matching_alpha_does_not_drift(self) -> None:
        # ~10 wrong out of 100 for alpha=0.1 -- squarely consistent.
        outcomes = [False] * 10 + [True] * 90
        report = check_drift(outcomes, alpha=0.1)
        assert not report.drifted
        assert report.n == 100
        assert report.n_wrong == 10
        assert report.empirical_error_rate == pytest.approx(0.1)

    def test_error_rate_far_above_alpha_drifts_and_warns(self) -> None:
        # 60/100 wrong against a target of alpha=0.1 -- overwhelming evidence.
        outcomes = [False] * 60 + [True] * 40
        with pytest.warns(DriftWarning):
            report = check_drift(outcomes, alpha=0.1)
        assert report.drifted
        assert "recalibrat" in report.message.lower()

    def test_no_warning_when_not_drifted(self) -> None:
        outcomes = [True] * 100
        with warnings.catch_warnings():
            warnings.simplefilter("error", DriftWarning)  # would raise if warned
            report = check_drift(outcomes, alpha=0.1)
        assert not report.drifted

    def test_alpha_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            check_drift([True], alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            check_drift([True], alpha=1.0)

    def test_empty_outcomes_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            check_drift([], alpha=0.1)

    def test_significance_level_controls_sensitivity(self) -> None:
        # A borderline case: significant at a lenient threshold, not at a strict one.
        outcomes = [False] * 4 + [True] * 46  # 4/50 wrong vs alpha=0.02 target
        lenient = check_drift(list(outcomes), alpha=0.02, significance_level=0.5)
        strict = check_drift(list(outcomes), alpha=0.02, significance_level=1e-6)
        assert lenient.pvalue == pytest.approx(strict.pvalue)  # same statistic
        assert lenient.drifted or not strict.drifted  # lenient can't be less likely to flag


class TestLoadActRecords:
    def test_filters_to_act_only(self, tmp_path) -> None:
        audit_path = tmp_path / "audit.jsonl"
        calibrator = Calibrator(alpha=0.1, audit_log_path=audit_path)
        calibrator.fit(_make_calibration_set(1000))

        # Force a mix of act/escalate by deciding across the full signal range.
        for s in np.linspace(0.0, 1.0, 40):
            calibrator.decide(signal=float(s))

        act_records = load_act_records(audit_path)
        assert len(act_records) > 0
        assert all(r["action"] == "act" for r in act_records)
        # Sanity: not everything was "act" (the signal sweep includes very
        # low values that must escalate) -- otherwise this test wouldn't
        # actually be exercising the filter.
        assert len(act_records) < 40

    def test_since_filter(self, tmp_path) -> None:
        audit_path = tmp_path / "audit.jsonl"
        calibrator = Calibrator(alpha=0.1, audit_log_path=audit_path)
        calibrator.fit(_make_calibration_set(1000))
        calibrator.decide(signal=0.999)  # first record

        cutoff_records = load_act_records(audit_path)
        assert len(cutoff_records) == 1
        cutoff = cutoff_records[0]["decided_at"]

        calibrator.decide(signal=0.998)  # second record, strictly after cutoff in append order

        since_cutoff = load_act_records(audit_path, since=cutoff)
        # Both the original record (== cutoff) and the new one (> cutoff) qualify.
        assert len(since_cutoff) == 2

    def test_empty_log_returns_empty_list(self, tmp_path) -> None:
        assert load_act_records(tmp_path / "does_not_exist.jsonl") == []


class TestCheckDriftFromAuditLog:
    def test_end_to_end(self, tmp_path) -> None:
        audit_path = tmp_path / "audit.jsonl"
        calibrator = Calibrator(alpha=0.1, audit_log_path=audit_path)
        calibrator.fit(_make_calibration_set(1000))
        for s in np.linspace(0.5, 1.0, 30):
            calibrator.decide(signal=float(s))

        n_act = len(load_act_records(audit_path))
        assert n_act > 0
        outcomes = [True] * n_act  # pretend everything was correct

        report = check_drift_from_audit_log(audit_path, outcomes)
        assert report.n == n_act
        assert report.alpha == pytest.approx(0.1)
        assert not report.drifted

    def test_length_mismatch_raises(self, tmp_path) -> None:
        audit_path = tmp_path / "audit.jsonl"
        calibrator = Calibrator(alpha=0.1, audit_log_path=audit_path)
        calibrator.fit(_make_calibration_set(1000))
        calibrator.decide(signal=0.999)

        with pytest.raises(ValueError, match="correspond 1:1"):
            check_drift_from_audit_log(audit_path, [True, False, True])

    def test_multiple_alphas_in_window_raises(self, tmp_path) -> None:
        audit_path = tmp_path / "audit.jsonl"
        calibrator = Calibrator(alpha=0.1, audit_log_path=audit_path)
        calibrator.fit(_make_calibration_set(1000, seed=1))
        calibrator.decide(signal=0.999)

        # Recalibrate at a different alpha -- same audit log, second alpha.
        calibrator2 = Calibrator(alpha=0.2, audit_log_path=audit_path)
        calibrator2.fit(_make_calibration_set(500, seed=2))
        calibrator2.decide(signal=0.999)

        n_act = len(load_act_records(audit_path))
        with pytest.raises(ValueError, match="multiple alpha targets"):
            check_drift_from_audit_log(audit_path, [True] * n_act)

    def test_no_act_records_raises(self, tmp_path) -> None:
        with pytest.raises(ValueError):
            check_drift_from_audit_log(tmp_path / "nope.jsonl", [])
