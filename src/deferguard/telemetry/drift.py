"""Drift monitoring: compare the live "act" error rate against the
calibrated alpha target, once delayed ground truth becomes available.

This is a monitoring signal, not a recalibration trigger: ``check_drift``
and ``check_drift_from_audit_log`` return a report and optionally emit a
``DriftWarning`` -- they never call ``Calibrator.recalibrate()`` or modify
any calibration state. Deciding what to do about drift (recalibrate,
page someone, just note it) is the caller's call, matching
``docs/understanding_the_guarantee.md``'s point that DeferGuard cannot
know on its own when live traffic has stopped being exchangeable with the
calibration set -- this module is one way to get evidence of that, not an
automatic fix for it.

Why ground truth has to be caller-correlated
-----------------------------------------------
``persistence/audit_log.py``'s record schema (spec section 4.5, unchanged
here) logs ``action``, ``signal``, ``threshold``, ``alpha``,
``n_calibration``, ``calibrated_at``, and ``decided_at`` for every
decision -- but no unique per-decision ID. Ground truth for an "act"
decision typically arrives later and out of band (e.g. a human review
queue, a delayed customer complaint), through whatever system the caller
already uses to track individual cases -- DeferGuard has no visibility
into that system and cannot invent a join key that doesn't exist in the
Phase 1 log format. So this module's contract is explicit: ``load_act_records``
reads the audit log and returns act decisions in a fixed order (oldest
first); the caller supplies ground-truth outcomes in that same order,
however they correlated it on their end. Get the correlation wrong and
you get a wrong drift report -- but that is true of any drift-monitoring
system layered on a log without IDs, not a hidden trap specific to this
one; it is stated here rather than left implicit.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path  # noqa: F401  (referenced in type hints as a string literal)

from scipy import stats


class DriftWarning(UserWarning):
    """Raised when the observed live "act" error rate is significantly
    worse than the calibration's target alpha -- evidence recalibration
    may be due, per docs/understanding_the_guarantee.md's exchangeability
    caveat. Does not trigger any automatic action."""


@dataclass(frozen=True)
class DriftReport:
    """Result of comparing observed outcomes against a calibrated alpha target."""

    n: int
    """Number of "act" decisions with known ground truth in this report."""

    n_wrong: int
    """How many of those were actually wrong."""

    empirical_error_rate: float
    """``n_wrong / n``."""

    alpha: float
    """The calibrated target this was compared against."""

    pvalue: float
    """One-sided binomial test p-value: how surprising is ``n_wrong`` out of
    ``n`` if the true error rate were exactly ``alpha``? Small values are
    evidence the true live error rate exceeds alpha."""

    drifted: bool
    """``pvalue < significance_level`` -- whether this report counts as drift."""

    message: str


def check_drift(
    outcomes: "list[bool] | tuple[bool, ...]",
    alpha: float,
    significance_level: float = 0.05,
) -> DriftReport:
    """Compare observed "act" outcomes against the calibrated alpha target.

    Parameters
    ----------
    outcomes:
        One entry per "act" decision whose ground truth is now known:
        ``True`` if that decision was correct, ``False`` if wrong. Order
        doesn't matter for this function (only the counts do) -- ordering
        only matters when correlating against ``load_act_records``, see
        ``check_drift_from_audit_log``.
    alpha:
        The calibration's target error rate to compare against.
    significance_level:
        How surprising ``n_wrong`` has to be (under a true rate of
        ``alpha``) before this is flagged as drift, via a one-sided
        binomial test rather than a bare ``empirical_error_rate > alpha``
        comparison -- a raw comparison would flag drift on ordinary
        sampling noise for small ``n``, exactly the kind of false alarm
        this project's other statistical checks (e.g.
        ``core.validation.check_distribution_shift``) are built to avoid.

    Emits ``DriftWarning`` (does not raise, does not recalibrate anything)
    when drift is detected.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(outcomes)
    if n == 0:
        raise ValueError("outcomes must be non-empty")

    n_wrong = sum(1 for o in outcomes if not o)
    empirical_error_rate = n_wrong / n
    pvalue = stats.binomtest(n_wrong, n, alpha, alternative="greater").pvalue
    drifted = pvalue < significance_level

    message = (
        f"Live selective error rate {n_wrong}/{n} ({empirical_error_rate:.1%}) is "
        f"significantly (p={pvalue:.2e}) worse than the calibrated target "
        f"alpha={alpha:.1%} -- consider recalibrating on a fresh batch."
        if drifted
        else f"Live selective error rate {n_wrong}/{n} ({empirical_error_rate:.1%}) is "
        f"consistent with the calibrated target alpha={alpha:.1%} (p={pvalue:.2e})."
    )

    report = DriftReport(
        n=n,
        n_wrong=n_wrong,
        empirical_error_rate=empirical_error_rate,
        alpha=alpha,
        pvalue=pvalue,
        drifted=drifted,
        message=message,
    )

    if drifted:
        warnings.warn(message, DriftWarning, stacklevel=2)

    return report


def load_act_records(
    audit_log_path: "str | Path",
    since: "str | None" = None,
) -> list[dict]:
    """Read ``action == "act"`` records from an audit log, oldest first.

    ``since`` is an optional ISO-8601 timestamp string; if given, only
    records with ``decided_at >= since`` are returned (string comparison,
    which is correct for ISO-8601 timestamps in the same timezone
    convention the audit log itself always writes -- UTC, per
    ``persistence.audit_log.AuditLog.append``).

    Returns the raw record dicts (with ``signal``, ``threshold``, ``alpha``,
    ``calibrated_at``, ``decided_at``) -- there is no ground-truth field to
    return, per the module docstring; pair these with your own
    ground-truth outcomes, in this same order, and pass both to
    ``check_drift_from_audit_log``.
    """
    from deferguard.persistence.audit_log import AuditLog

    records = AuditLog(audit_log_path).read_all()
    act_records = [r for r in records if r.get("action") == "act"]
    if since is not None:
        act_records = [r for r in act_records if r["decided_at"] >= since]
    return act_records


def check_drift_from_audit_log(
    audit_log_path: "str | Path",
    outcomes: "list[bool] | tuple[bool, ...]",
    since: "str | None" = None,
    significance_level: float = 0.05,
) -> DriftReport:
    """Convenience wrapper: load act records from the audit log and check
    drift against them in one call.

    ``outcomes`` must have the same length as, and be in the same order
    as, ``load_act_records(audit_log_path, since=since)`` -- see the
    module docstring for why this correlation is the caller's
    responsibility. Raises ``ValueError`` on a length mismatch rather than
    silently zipping a truncated or misaligned pairing.

    ``alpha`` is taken from the act records themselves rather than passed
    separately: if the calibration was recalibrated partway through the
    window (different records show different ``alpha`` values), this
    raises rather than silently picking one, since averaging or ignoring
    the mismatch would produce a drift report against a target that was
    never actually in force for the whole window.
    """
    act_records = load_act_records(audit_log_path, since=since)
    if len(act_records) != len(outcomes):
        raise ValueError(
            f"outcomes has {len(outcomes)} entries but {len(act_records)} act "
            "records were found in the audit log for this window -- these must "
            "correspond 1:1, in order (see module docstring)."
        )
    if not act_records:
        raise ValueError("no act records found for this window")

    alphas = {r["alpha"] for r in act_records}
    if len(alphas) > 1:
        raise ValueError(
            f"act records in this window span multiple alpha targets ({sorted(alphas)}) "
            "-- the calibration was recalibrated partway through; narrow the "
            "'since' window to a single calibration, or call check_drift() "
            "directly with a manually-partitioned set of outcomes."
        )
    (alpha,) = alphas

    return check_drift(outcomes, alpha, significance_level=significance_level)
