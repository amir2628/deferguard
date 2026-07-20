"""Threshold selection with a finite-sample selective-risk guarantee.

Foundational method
--------------------
Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2022/2024).
"Conformal Risk Control." ICLR 2024 (first posted 2022). arXiv:2208.02814.

That paper controls the *unconditional* expected loss of a monotone,
right-continuous, B-bounded loss family ``L_i(lambda)`` via

    lambda_hat = inf{ lambda : (n / (n+1)) * R_hat_n(lambda) + B / (n+1) <= alpha }

where ``R_hat_n(lambda) = (1/n) * sum_i L_i(lambda)`` averages over *all*
n calibration points at every candidate lambda, and guarantees
``E[L_{n+1}(lambda_hat)] <= alpha`` (Theorem 2.1) whenever the loss family
is non-increasing in lambda, right-continuous, bounded by B, and the
calibration/test points are exchangeable.

Why that formula cannot simply be ported to a selective risk
--------------------------------------------------------------
DeferGuard's guarantee (spec section 2) is a *conditional* statement --
"at most alpha% of ACT decisions are wrong", i.e. P(wrong | act) <= alpha
-- not the unconditional E[loss * 1(act)] <= alpha that Theorem 2.1
literally bounds. An earlier version of this module tried the obvious
fix: replace the fixed, full-sample average with a *selective* average
over only the acted-on subgroup at each candidate threshold,

    n(lambda) = #{i : signal_i >= lambda}
    k(lambda) = #{i : signal_i >= lambda and loss_i == 1}
    R_hat_corrected(lambda) = (n(lambda)/(n(lambda)+1)) * (k(lambda)/n(lambda))
                               + 1 / (n(lambda) + 1)

and searched for the smallest lambda with ``R_hat_corrected(lambda) <=
alpha``, using Angelopoulos et al.'s exact correction form with B=1 applied
to the subgroup instead of the full sample.

**This does not work, and it was caught, not shipped.** Theorem 2.1's proof
relies on the risk being a symmetric function of the *fixed* set of n
exchangeable calibration points at every candidate lambda -- swapping in a
threshold-dependent, data-selected subgroup of size n(lambda) breaks that
symmetry (whether a given point is even counted depends on its own signal
value relative to lambda, not just its "slot"). The intuition sounds
plausible, but a plausible-sounding generalization of a proof's *formula*
is not the same as the formula still being covered by the *proof*, and this
is exactly the gap: nothing here is a return to the unconditional
E[loss*1(act)] object the theorem is actually about. A Monte Carlo check
(1000s of repeated calibration draws against a known ground-truth process,
the same technique used in ``tests/coverage_validation/synthetic/``) showed
real, systematic under-coverage from this construction -- e.g. at
n=250, alpha=0.05 with a perfectly-calibrated synthetic signal, the mean
*true* selective risk at the selected threshold was ~0.067 against a
target of 0.05, consistently across hundreds of trials, not attributable to
single-draw variance (a 300-trial pooled binomial test rejected "true risk
<= 0.05" at p < 1e-13). Per this project's own ground rules: a design
that turns out to be wrong once real code is written gets flagged and
fixed here, not shipped with a confident-sounding docstring -- which is
exactly the failure mode section 7.2 of the spec exists to catch.

What this module actually implements
--------------------------------------
A **Bonferroni-corrected, simultaneous Clopper-Pearson bound** over a
small, fixed, pre-specified grid of candidate thresholds:

1. Fix a grid of ``N_GRID_POINTS`` candidate act-set sizes, log-spaced from
   ``min_n_act`` up to ``n`` (the total calibration size). Each grid point
   corresponds to a threshold lambda_j = the signal value such that exactly
   that many calibration examples have signal >= lambda_j. This grid is
   chosen from the *signal values only*, before looking at correctness --
   it does not depend on which threshold ends up looking good, which is
   what makes the union bound below valid.
2. For each grid point (ascending n_act, i.e. descending lambda), compute
   the exact one-sided Clopper-Pearson upper confidence bound on the true
   selective error rate at confidence level ``1 - alpha/m`` (m = number of
   grid points): the smallest p such that
   ``P(Binomial(n_act, p) <= k_act) = alpha/m``, computed via the standard
   Beta-quantile identity ``UCB = Beta.ppf(1 - alpha/m; k_act+1, n_act-k_act)``.
3. Select the smallest lambda (largest act set) whose UCB is <= alpha.

Because each of the m grid points gets an individually valid (1 - alpha/m)
upper confidence bound, a union bound gives: with probability >= 1 - alpha
over the calibration draw, *every* grid point's true selective risk is
simultaneously below its own UCB. Whichever threshold this procedure ends
up selecting is one of those m grid points, so on that (>= 1-alpha
probability) event, its true selective risk is also <= its UCB <= alpha.

This is deliberately a **stronger guarantee type** than vanilla CRC's: a
*training-conditional* (high-probability-over-the-calibration-draw) bound
on the realized threshold's true risk, not just a bound on the risk
averaged over hypothetical re-calibrations. That is arguably a better match
for what a caller intuitively wants from "at most alpha% of ACT decisions
are wrong" (a statement about *this* calibration, not an average over
re-runs) -- but it is honestly a harder statistical target, and requires
more calibration data than the (now known to be invalid) naive selective
port of the marginal CRC formula would have suggested. See
``core.validation.derive_minimum_n`` for the corresponding minimum-n
derivation, and ``tests/coverage_validation/synthetic/`` for the empirical
validation table this design is checked against, including a documented
comparison against the discarded naive approach.

``N_GRID_POINTS = 6`` was chosen via the same Monte Carlo sweep: fewer grid
points means a smaller Bonferroni tax (alpha/m is less severe) and more
statistical power, at the cost of coarser threshold resolution; 6 gave a
good power/conservatism balance across the tested alpha range without
being so coarse that reasonable thresholds were skipped over. This is a
tuning constant, not a mathematical necessity, and is a reasonable target
for revisiting if the coverage-validation suite's numbers suggest otherwise.

Phase 3 addition: cost-aware calibration (escalation-rate budget)
------------------------------------------------------------------
``select_threshold`` accepts an optional ``max_escalation_rate``: a cap on
the fraction of calibration examples that fall in the "escalate" set at
the selected threshold. This needs no new statistical machinery -- an
escalation-rate budget of at most ``b`` is exactly a floor on the act-set
size, ``n_act >= ceil((1 - b) * n)``, which is the same ``min_n_act``
parameter this method already accepts for a different reason (see
``core.validation.min_n_act_floor``). Cost-aware search simply takes the
larger of the two floors before running the identical grid search.

**The conflict case, made explicit, not silently resolved.** alpha (an
error-rate target) and ``max_escalation_rate`` (a budget on how often a
human is paged) are independent constraints and can conflict: the
smallest act-set that certifies alpha might require escalating more often
than the budget allows. When ``max_escalation_rate`` is set, this method
runs the search *twice* -- once unconstrained (to learn whether alpha is
achievable at all) and once with the budget floor applied (the result
actually returned) -- roughly doubling the cost of a cost-aware ``fit()``
call relative to an ordinary one. If the unconstrained search succeeds but
the budget-constrained one does not, ``ThresholdResult.conflict=True`` and
``achieved=False``: DeferGuard fails closed (escalates everything) exactly
like the ordinary "alpha uncertifiable" case, rather than silently
exceeding the escalation budget to hit alpha, or silently exceeding alpha
to respect the budget. ``alpha_only_n_act`` (the act-set size that *would*
have certified alpha, ignoring the budget) is surfaced on conflict so the
caller can see concretely what escalation rate would be needed and make an
informed choice -- raise alpha, loosen the budget, or collect more data --
instead of an opaque full-escalation fallback.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy import stats

N_GRID_POINTS = 6
"""Number of candidate thresholds in the Bonferroni grid. See module
docstring for the derivation of this constant."""


@dataclass(frozen=True)
class ThresholdResult:
    """Outcome of a risk-control threshold search."""

    threshold: float
    """Selected act-vs-escalate threshold (act iff signal >= threshold)."""

    achieved: bool
    """False if no grid candidate satisfies the target risk -- lambda_hat
    falls back to "escalate everything" (+inf)."""

    n_act: int
    """Number of calibration examples that would act at this threshold."""

    empirical_risk: float
    """Raw (uncorrected) selective risk k(lambda)/n(lambda) at the chosen
    threshold, for diagnostics -- NOT the quantity bounded by alpha."""

    corrected_risk: float
    """The Bonferroni-corrected Clopper-Pearson upper confidence bound on
    the true selective risk at the chosen threshold. This is the quantity
    guaranteed (with probability >= 1 - alpha over the calibration draw)
    to be an honest upper bound."""

    max_escalation_rate: float | None = None
    """Echoes the ``max_escalation_rate`` argument this result was computed
    with. ``None`` when cost-aware calibration was not requested -- the
    remaining cost-aware fields below are only meaningful when this is set."""

    conflict: bool = False
    """True iff alpha was achievable on its own but not simultaneously with
    ``max_escalation_rate`` -- see the module docstring's "conflict case"
    section. When True, ``achieved`` is False (fail closed), and
    ``alpha_only_n_act``/``alpha_only_achieved`` describe what alpha alone
    would have required."""

    alpha_only_achieved: bool | None = None
    """Whether alpha was certifiable when ignoring the escalation budget.
    ``None`` when ``max_escalation_rate`` was not requested (this field was
    never computed, to avoid doubling the cost of an ordinary call)."""

    alpha_only_n_act: int | None = None
    """The act-set size that would have certified alpha, ignoring the
    escalation budget -- only populated when ``max_escalation_rate`` was
    requested. Lets a caller facing ``conflict=True`` see concretely what
    escalation rate alpha alone would have needed."""


class RiskControlMethod(ABC):
    """Interface for a threshold-selection method with a risk guarantee.

    Kept abstract so a second implementation can be added without changing
    ``core.calibrator.Calibrator``'s public API. Phase 3 used this
    extensibility for cost-aware calibration (``max_escalation_rate``,
    threaded through the existing ``ConformalRiskControl`` rather than a
    new class -- see the module docstring's "cost-aware calibration"
    section). A Learn-Then-Test (LTT) implementation -- needed once losses
    become genuinely non-monotone or multi-objective in a way cost-aware
    calibration's simple floor-translation can't express -- remains a real,
    reserved future use of this same interface, not something built here.
    """

    @abstractmethod
    def select_threshold(
        self,
        signals: np.ndarray,
        losses: np.ndarray,
        alpha: float,
        min_n_act: int = 1,
        max_escalation_rate: float | None = None,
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
            "act" set for a threshold to be considered valid. Small values
            are fine here (the Clopper-Pearson bound is self-regulating --
            it simply won't be tight enough to satisfy alpha for a tiny
            act set); the real practical floor on calibration-set size is
            ``core.validation.derive_minimum_n``, applied to the *total*
            calibration size before this method is ever called.
        max_escalation_rate:
            Optional cap on the fraction of calibration examples that fall
            in the "escalate" set at the selected threshold (Phase 3
            cost-aware calibration -- see the module docstring). ``None``
            (default) preserves this method's original behavior exactly.
            Implementations that support this must document the conflict
            behavior when alpha and the budget can't both be satisfied
            (see ``ThresholdResult.conflict``).
        """
        raise NotImplementedError


class ConformalRiskControl(RiskControlMethod):
    """Bonferroni-corrected simultaneous Clopper-Pearson threshold selection.

    See the module docstring for the full derivation, including why this
    replaced an earlier, invalid attempt at porting Angelopoulos et al.'s
    formula directly to the selective risk. Named ``ConformalRiskControl``
    (matching ``core.calibrator``'s ``method="crc"``) because it is still
    squarely in the conformal risk control family -- distribution-free,
    exchangeability-based, no retraining -- just with the additional
    simultaneous-validity correction the selective setting requires.
    """

    def __init__(self, n_grid_points: int = N_GRID_POINTS) -> None:
        if n_grid_points < 1:
            raise ValueError(f"n_grid_points must be >= 1, got {n_grid_points}")
        self.n_grid_points = n_grid_points

    def select_threshold(
        self,
        signals: np.ndarray,
        losses: np.ndarray,
        alpha: float,
        min_n_act: int = 1,
        max_escalation_rate: float | None = None,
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

        if max_escalation_rate is None:
            return self._search(signals, losses, alpha, min_n_act, n)

        if not (0.0 <= max_escalation_rate <= 1.0):
            raise ValueError(
                f"max_escalation_rate must be in [0, 1], got {max_escalation_rate}"
            )

        # See module docstring's "cost-aware calibration" section: an
        # escalation budget of at most `b` is exactly a floor on the
        # act-set size, n_act >= ceil((1-b)*n) -- the same min_n_act this
        # method already accepts for a different reason. Run twice: once
        # unconstrained (to know whether alpha is achievable at all, for
        # the conflict diagnosis below), once with the budget floor
        # applied (the result actually used).
        alpha_only = self._search(signals, losses, alpha, min_n_act, n)
        min_n_act_budget = math.ceil((1.0 - max_escalation_rate) * n)
        combined_min_n_act = max(min_n_act, min_n_act_budget)
        budget_constrained = self._search(signals, losses, alpha, combined_min_n_act, n)

        alpha_only_achieved = alpha_only.achieved
        alpha_only_n_act = alpha_only.n_act if alpha_only.achieved else None

        if budget_constrained.achieved:
            return ThresholdResult(
                threshold=budget_constrained.threshold,
                achieved=True,
                n_act=budget_constrained.n_act,
                empirical_risk=budget_constrained.empirical_risk,
                corrected_risk=budget_constrained.corrected_risk,
                max_escalation_rate=max_escalation_rate,
                conflict=False,
                alpha_only_achieved=alpha_only_achieved,
                alpha_only_n_act=alpha_only_n_act,
            )

        # Budget-constrained search failed. Fail closed (escalate
        # everything) either way, but distinguish *why*: `conflict=True`
        # means alpha was achievable on its own and the budget is what
        # blocked it -- a genuine, diagnosable tradeoff, not "not enough
        # data/signal for alpha at all".
        return ThresholdResult(
            threshold=math.inf, achieved=False, n_act=0,
            empirical_risk=math.nan, corrected_risk=math.nan,
            max_escalation_rate=max_escalation_rate,
            conflict=alpha_only_achieved,
            alpha_only_achieved=alpha_only_achieved,
            alpha_only_n_act=alpha_only_n_act,
        )

    def _search(
        self,
        signals: np.ndarray,
        losses: np.ndarray,
        alpha: float,
        min_n_act: int,
        n: int,
    ) -> ThresholdResult:
        """The original (pre-Phase-3), budget-unaware grid search. Kept as
        a private helper so cost-aware calibration can run it twice (see
        ``select_threshold``) without duplicating the search logic."""
        min_n_act = max(min_n_act, 1)
        if min_n_act > n:
            return ThresholdResult(
                threshold=math.inf, achieved=False, n_act=0,
                empirical_risk=math.nan, corrected_risk=math.nan,
            )

        # Pre-specified grid of candidate act-set sizes, chosen from n alone
        # (not from the data) -- this is what makes the union bound valid.
        # Ascending n_act == descending lambda: we walk from the smallest,
        # most conservative act set toward the full calibration set.
        candidate_n_acts = np.unique(
            np.round(
                np.geomspace(min_n_act, n, min(self.n_grid_points, n - min_n_act + 1))
            ).astype(int)
        )
        m = len(candidate_n_acts)
        delta = alpha / m

        order = np.argsort(-signals, kind="stable")  # descending signal
        sorted_signals = signals[order]

        # UCB is NOT monotone in n_act -- it can pass, fail, then pass again
        # as n_act grows (more zero/low-error data tightens the bound, but
        # each additional lower-signal point also risks adding an error that
        # loosens it). So we cannot stop at the first passing candidate: that
        # would return the smallest (most conservative) passing act set
        # instead of the smallest lambda / largest act set the class
        # docstring promises. Scan every candidate and keep the last (i.e.
        # largest n_act, since candidate_n_acts is ascending) one that passes.
        best: ThresholdResult | None = None
        for n_act_target in candidate_n_acts:
            lam = float(sorted_signals[n_act_target - 1])
            act_mask = signals >= lam
            n_act = int(act_mask.sum())  # ties can make this >= n_act_target
            k_act = int(losses[act_mask].sum())

            ucb = 1.0 if k_act == n_act else float(
                stats.beta.ppf(1 - delta, k_act + 1, n_act - k_act)
            )

            if ucb <= alpha:
                best = ThresholdResult(
                    threshold=lam,
                    achieved=True,
                    n_act=n_act,
                    empirical_risk=k_act / n_act,
                    corrected_risk=ucb,
                )

        if best is not None:
            return best

        # No grid candidate certified the target risk: fall back to
        # "escalate everything" (lambda_max = +inf) rather than presenting
        # an uncertified number, mirroring Angelopoulos et al.'s "when the
        # set is empty, lambda_hat = lambda_max" fallback.
        return ThresholdResult(
            threshold=math.inf, achieved=False, n_act=0,
            empirical_risk=math.nan, corrected_risk=math.nan,
        )
