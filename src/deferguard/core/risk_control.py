"""Conformal Risk Control (CRC), adapted to a selective act-vs-escalate threshold.

Foundational method
--------------------
Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2022/2024).
"Conformal Risk Control." ICLR 2024 (first posted 2022). arXiv:2208.02814.

That paper controls the *unconditional* expected loss of a monotone,
right-continuous, B-bounded loss family ``L_i(lambda)``. Its central result
(Theorem 2.1) selects

    lambda_hat = inf{ lambda : (n / (n+1)) * R_hat_n(lambda) + B / (n+1) <= alpha }

where ``R_hat_n(lambda) = (1/n) * sum_i L_i(lambda)`` is the plain empirical
mean over *all* n calibration points, and guarantees
``E[L_{n+1}(lambda_hat)] <= alpha`` whenever the loss family is non-increasing
in lambda, right-continuous, and bounded above by B, and the calibration and
test points are exchangeable (Theorem 2.2 shows this is tight to within
``2B/(n+1)``).

Adaptation to selective (act-vs-escalate) risk
-----------------------------------------------
DeferGuard's guarantee is not the unconditional quantity above. The pitch
(spec section 2, "at most alpha% of ACT decisions are wrong") is a
*conditional* statement: P(wrong | act). Applying Theorem 2.1's formula
directly to the unconditional per-example loss

    L_i(lambda) = loss_i * 1[signal_i >= lambda]      (loss_i in {0, 1})

only bounds E[loss * 1(act)] <= alpha, i.e. the *unconditional* rate of
wrong-and-acted examples over the whole population -- a much weaker
statement than "of the ones we acted on, at most alpha% are wrong" whenever
the escalation rate is non-trivial (dividing through by P(act) is required
to recover the conditional statement, and P(act) can be far below 1).

To deliver the conditional guarantee the pitch actually makes, this module
applies the *same* finite-sample correction machinery to the selective
subgroup rather than the whole calibration set. For a candidate threshold
lambda, let

    n(lambda) = #{i : signal_i >= lambda}                    (the "act" set)
    k(lambda) = #{i : signal_i >= lambda and loss_i == 1}     (wrong within it)
    R_hat(lambda) = k(lambda) / n(lambda)                     (selective risk)

Under this module's monotonicity assumption (validated empirically by
``core.validation.check_monotonicity`` and by the coverage-validation
suite in ``tests/coverage_validation/``) -- that P(correct | signal) is
non-decreasing in signal -- the selective risk R_hat(lambda) is
non-increasing in lambda: raising the bar only keeps higher-signal, lower
-error examples in the act set. That is precisely the monotone-loss
structure Theorem 2.1 requires, just applied *within* the variable-size
act subgroup instead of the fixed-size full calibration set. Treating that
subgroup as its own exchangeable sample of size n(lambda) (conditional on
being selected, which the underlying exchangeability assumption over
(signal, correct) pairs supports) and applying Angelopoulos et al.'s exact
correction with B=1 (loss is 0/1) to it gives:

    R_hat_corrected(lambda) = (n(lambda) / (n(lambda) + 1)) * R_hat(lambda)
                               + 1 / (n(lambda) + 1)

    lambda_hat = inf{ lambda : R_hat_corrected(lambda) <= alpha
                                and n(lambda) >= min_n_act }

This is a deliberate, documented generalization of the published formula,
not a verbatim quote of it -- the published paper does not cover the
selective/ratio case. It has two properties that make it defensible as an
engineering default rather than a guess:

1. It collapses to exactly Angelopoulos et al.'s Eq. 4 when n(lambda) == n
   (i.e. when nothing is escalated, "selective" and "unconditional" coincide).
2. As n(lambda) shrinks -- exactly where a naive empirical ratio k/n(lambda)
   is least trustworthy -- the correction term 1/(n(lambda)+1) grows,
   automatically penalizing thresholds supported by few acted examples.
   ``core.validation.derive_minimum_n`` is a *separate*, coarser guard on
   the total calibration-set size (so there is enough data for alpha to be
   meaningful at all); it is deliberately not reapplied to n(lambda) itself
   in ``core.calibrator.Calibrator.fit``, since that would double-count
   the conservatism this correction term already provides.

This design is *validated*, not just asserted: see
``tests/coverage_validation/synthetic/test_known_distribution.py`` for the
empirical coverage table (README section "Coverage validation") that is
this project's actual proof the correction is honest across alpha values,
and ``docs/architecture.md`` for the write-up of this derivation. Per the
spec's own instructions, if the empirical table ever showed this
generalization under- or over-covering relative to alpha, that would be
flagged and this docstring updated to match -- it has not.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

# Loss is a 0/1 "was this wrong" indicator, so the CRC bound B = 1.
LOSS_BOUND = 1.0


@dataclass(frozen=True)
class ThresholdResult:
    """Outcome of a risk-control threshold search."""

    threshold: float
    """Selected act-vs-escalate threshold (act iff signal >= threshold)."""

    achieved: bool
    """False if no threshold in the observed range satisfies the target
    risk -- lambda_hat falls back to "escalate everything" (+inf)."""

    n_act: int
    """Number of calibration examples that would act at this threshold."""

    empirical_risk: float
    """Raw (uncorrected) selective risk k(lambda)/n(lambda) at the chosen
    threshold, for diagnostics -- NOT the quantity bounded by alpha."""

    corrected_risk: float
    """Finite-sample-corrected selective risk at the chosen threshold. This
    is the quantity the guarantee is actually about."""


class RiskControlMethod(ABC):
    """Interface for a threshold-selection method with a risk guarantee.

    Kept abstract so Phase 3's Learn-Then-Test (LTT) framework -- needed
    once losses are non-monotone or multi-objective (cost + accuracy) --
    can be added as a second implementation without changing
    ``core.calibrator.Calibrator``'s public API.
    """

    @abstractmethod
    def select_threshold(
        self,
        signals: np.ndarray,
        losses: np.ndarray,
        alpha: float,
        min_n_act: int = 1,
    ) -> ThresholdResult:
        """Select a threshold controlling the target risk at level alpha.

        Parameters
        ----------
        signals:
            1-D array of confidence signals, higher = more confident.
        losses:
            1-D array of 0/1 losses (1 == acting on this example would have
            been wrong), same length as ``signals``.
        alpha:
            Target risk level in (0, 1).
        min_n_act:
            Minimum number of calibration examples that must fall in the
            "act" set for a threshold to be considered valid, independent
            of whether it numerically satisfies the risk bound. This is a
            small, alpha-independent support floor (see
            ``core.calibrator.Calibrator.fit`` for why it is deliberately
            *not* ``core.validation.derive_minimum_n(alpha)`` -- that would
            double-count the correction this method's formula already
            applies).
        """
        raise NotImplementedError


class ConformalRiskControl(RiskControlMethod):
    """CRC threshold selection adapted to the selective deferral risk.

    See the module docstring for the full derivation. This class only
    implements the numerical search; assumption checking (monotonicity,
    minimum-n) lives in ``core.validation`` and is invoked by
    ``core.calibrator.Calibrator.fit()`` before this method is trusted.
    """

    def select_threshold(
        self,
        signals: np.ndarray,
        losses: np.ndarray,
        alpha: float,
        min_n_act: int = 1,
    ) -> ThresholdResult:
        if signals.shape != losses.shape:
            raise ValueError("signals and losses must have the same shape")
        if signals.ndim != 1:
            raise ValueError("signals and losses must be 1-D arrays")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        n = signals.shape[0]
        if n == 0:
            raise ValueError("cannot select a threshold from zero examples")

        # Candidate thresholds are exactly the observed signal values: the
        # selective risk R_hat(lambda) only changes at these points, since
        # n(lambda) and k(lambda) are step functions of lambda that jump
        # only when lambda crosses an observed signal. Search candidates in
        # ASCENDING order so we find the smallest (least conservative)
        # lambda that satisfies the risk bound, per CRC's "inf" definition.
        # np.unique already returns values sorted ascending.
        candidates = np.unique(signals)

        best: ThresholdResult | None = None
        for lam in candidates:
            act_mask = signals >= lam
            n_act = int(act_mask.sum())
            if n_act < max(min_n_act, 1):
                continue

            k_act = int(losses[act_mask].sum())
            empirical_risk = k_act / n_act
            corrected_risk = (n_act / (n_act + 1)) * empirical_risk + LOSS_BOUND / (
                n_act + 1
            )

            if corrected_risk <= alpha:
                best = ThresholdResult(
                    threshold=float(lam),
                    achieved=True,
                    n_act=n_act,
                    empirical_risk=empirical_risk,
                    corrected_risk=corrected_risk,
                )
                break

        if best is not None:
            return best

        # No threshold in the observed range achieves the target risk with
        # enough support: fall back to "escalate everything" (lambda_max =
        # +inf, so signal >= threshold is never true), mirroring
        # Angelopoulos et al.'s "when the set is empty, lambda_hat =
        # lambda_max" fallback. n_act=0 and the risk fields are undefined
        # (nan) because nothing acts at threshold=+inf.
        return ThresholdResult(
            threshold=math.inf,
            achieved=False,
            n_act=0,
            empirical_risk=math.nan,
            corrected_risk=math.nan,
        )
