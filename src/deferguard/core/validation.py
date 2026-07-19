"""Assumption checks: minimum calibration size, monotonicity, distribution shift.

CRC's guarantee (see ``core.risk_control``) is only meaningful when three
assumptions hold. This module makes each one an explicit, checkable thing
rather than a footnote:

1. **Minimum calibration size** -- there must be enough data for the
   finite-sample correction to leave any headroom at the requested alpha.
   ``derive_minimum_n`` / ``check_minimum_n``.
2. **Monotonicity** -- higher signal must empirically correlate with a
   higher correctness rate, or the selected threshold is meaningless even
   though the arithmetic still produces a number. ``check_monotonicity``.
3. **Exchangeability** -- calibration and live data must be drawn from the
   same distribution. This is fundamentally *not* testable from the
   calibration set alone (it is a property of how live traffic relates to
   history, not a property of the history by itself), so DeferGuard cannot
   "check" it in the way it checks monotonicity. What it *can* do is (a)
   state the assumption in plain language on every guarantee (see
   ``core.decision``) and (b) offer a best-effort proxy -- comparing the
   signal distribution of two batches (e.g. the original calibration set
   vs. a fresh recalibration batch) for a statistically significant shift,
   which is evidence *against* exchangeability when it fires, though its
   absence is not evidence *for* it. ``check_distribution_shift``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


class InsufficientCalibrationDataError(Exception):
    """Raised when the calibration set is too small to make the requested
    alpha meaningful. See ``derive_minimum_n`` for the derivation."""


class MonotonicityWarning(UserWarning):
    """Raised when higher signal does not empirically correlate with a
    higher correctness rate in the calibration set. CRC's guarantee
    assumes monotonicity; when it's violated, the computed threshold is
    arithmetically well-defined but statistically meaningless."""


class DistributionShiftWarning(UserWarning):
    """Raised when two signal batches (e.g. the original calibration set
    and a fresh recalibration batch) differ enough to be evidence against
    the exchangeability assumption CRC relies on."""


# ---------------------------------------------------------------------------
# 1. Minimum calibration size
# ---------------------------------------------------------------------------

DEFAULT_SAFETY_MULTIPLIER = 10.0
"""See ``derive_minimum_n`` docstring for the derivation of this constant.
Empirically checked (not just asserted) via repeated-calibration Monte
Carlo sweeps (the same technique used in
``tests/coverage_validation/synthetic/test_known_distribution.py``): at
this multiplier, calibration sets right at the guard's boundary give
close to full achievability (the threshold search actually finds a
certifiable threshold, rather than refusing) for a well-separated
synthetic signal, across the tested alpha range. See
``docs/architecture.md`` for the recorded numbers, including the
much smaller (and wrong) minimum this project shipped with briefly before
the underlying algorithm in ``core.risk_control`` was corrected -- see
that module's docstring for what changed and why.
"""


def min_n_act_floor(alpha: float, n_grid_points: int | None = None) -> int:
    """The smallest acted-on set size that could *ever* certify ``alpha``, best case.

    See ``derive_minimum_n`` for the full derivation -- this is the bare
    theoretical floor (zero observed errors, no safety margin):
    ``ceil(log(delta) / log(1 - alpha))`` with ``delta = alpha / n_grid_points``.
    Reused by ``core.calibrator.Calibrator.fit`` to concentrate the
    threshold-search grid's candidates in the range where success is even
    possible, instead of wasting grid points on act-set sizes that could
    never pass regardless of how clean the data is.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_grid_points is None:
        from deferguard.core.risk_control import N_GRID_POINTS as n_grid_points
    delta = alpha / n_grid_points
    return math.ceil(math.log(delta) / math.log(1.0 - alpha))


def derive_minimum_n(
    alpha: float,
    safety_multiplier: float = DEFAULT_SAFETY_MULTIPLIER,
    n_grid_points: int | None = None,
) -> int:
    """Derive the minimum calibration-set size for a meaningful guarantee at ``alpha``.

    Derivation
    ----------
    ``core.risk_control.ConformalRiskControl`` selects a threshold via a
    Bonferroni-corrected, simultaneous Clopper-Pearson bound over
    ``n_grid_points`` (default ``core.risk_control.N_GRID_POINTS``)
    candidate act-set sizes, each tested at confidence level
    ``1 - alpha/n_grid_points``. For a candidate with ``n_act`` acted-on
    examples and zero observed errors (the best possible case), the exact
    one-sided Clopper-Pearson upper bound is

        UCB_best(n_act) = 1 - delta ** (1 / n_act),   delta = alpha / n_grid_points

    (the standard k=0 case of the Beta-quantile identity: solving
    ``(1-p)**n_act = delta`` for ``p``). For *any* threshold to be
    certifiable at all, we need at least one grid candidate where even
    this best case clears the target:

        1 - delta ** (1 / n_act) <= alpha
        n_act >= log(delta) / log(1 - alpha)

    Since the acted-on set size can be at most the total calibration size
    ``n``, requiring ``n`` itself to clear this floor is a *necessary* (not
    sufficient -- real data has errors, not the zero-error best case)
    precondition. To leave genuine headroom beyond the bare theoretical
    floor, the guard multiplies it by ``safety_multiplier``:

        n_min = ceil(safety_multiplier * ceil(log(delta) / log(1 - alpha)))

    ``safety_multiplier`` is the one constant here that is a judgment call
    rather than a mathematical necessity -- see ``DEFAULT_SAFETY_MULTIPLIER``
    for the empirical check behind the default of 10.
    """
    if safety_multiplier < 1.0:
        raise ValueError(f"safety_multiplier must be >= 1, got {safety_multiplier}")
    return math.ceil(safety_multiplier * min_n_act_floor(alpha, n_grid_points))


def check_minimum_n(
    n: int, alpha: float, safety_multiplier: float = DEFAULT_SAFETY_MULTIPLIER
) -> None:
    """Raise ``InsufficientCalibrationDataError`` if ``n`` is too small for ``alpha``.

    Also suggests, in the error message, the tightest alpha this many
    examples *would* support (via ``recommend_alpha``), so the caller gets
    an actionable next step instead of a bare failure.
    """
    n_min = derive_minimum_n(alpha, safety_multiplier)
    if n < n_min:
        tightest_alpha = recommend_alpha(n, safety_multiplier)
        raise InsufficientCalibrationDataError(
            f"Calibration set has n={n} examples, but alpha={alpha} requires "
            f"at least n={n_min} "
            "(see core.validation.derive_minimum_n for the derivation). "
            + (
                f"With n={n} examples, the tightest alpha you can honestly "
                f"target is approximately {tightest_alpha:.3f}. "
                "Either collect more labeled calibration examples or raise alpha."
                if tightest_alpha is not None
                else "Collect more labeled calibration examples before calibrating."
            )
        )


def recommend_alpha(
    n: int, safety_multiplier: float = DEFAULT_SAFETY_MULTIPLIER
) -> float | None:
    """Return the tightest (smallest) alpha that ``derive_minimum_n`` admits for ``n`` examples.

    ``derive_minimum_n`` has no simple closed-form inverse (it involves a
    log-ratio and a nested ceiling), so this inverts it numerically: since
    ``derive_minimum_n(alpha)`` is monotonically decreasing in ``alpha``
    (a smaller, more stringent target needs more data), a bisection search
    finds the smallest alpha whose required ``n_min`` is still <= ``n``.

    Returns ``None`` if even the loosest achievable alpha (as alpha -> 1)
    still requires more than ``n`` examples.
    """
    if n <= 0:
        return None
    lo, hi = 1e-6, 1.0 - 1e-9
    if derive_minimum_n(hi, safety_multiplier) > n:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if derive_minimum_n(mid, safety_multiplier) <= n:
            hi = mid
        else:
            lo = mid
    return hi


# ---------------------------------------------------------------------------
# 2. Monotonicity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MonotonicityCheckResult:
    """Result of checking whether higher signal correlates with correctness."""

    is_monotonic: bool
    spearman_rho: float
    spearman_pvalue: float
    n_bins: int
    bin_signal_means: list[float] = field(default_factory=list)
    bin_error_rates: list[float] = field(default_factory=list)
    inversion_fraction: float = 0.0
    significant_inversions: int = 0
    message: str = ""


def _tie_safe_bin_indices(sorted_signals: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Equal-frequency bin indices, adjusted so no bin boundary falls
    inside a run of identical signal values.

    ``np.array_split`` alone (the naive equal-frequency split) can place a
    boundary in the middle of a block of tied signal values. When that
    happens, the two resulting bins have the exact same signal value but
    can still have genuinely different empirical error rates (different
    examples, different luck) -- and ``check_monotonicity``'s pairwise
    Fisher exact test would flag that as a "significant local reversal",
    even though there is no real ordinal signal difference between the two
    bins for any threshold to act on. This is not hypothetical: it is
    exactly what happened validating this library against real local
    models (see docs/real_world_validation.md's "Harder-benchmark
    validation" section) -- a coarse, K-sample self-consistency signal
    produces heavy ties at the ceiling value, and two arbitrary halves of
    that tied block (split only by each example's incidental position in
    the input array) had real, different error rates purely because one
    half happened to contain more of a specific hard question category.

    Fix, chosen over the alternative of just excluding tied-boundary pairs
    from the reversal test: **re-bin so no boundary ever splits a tied
    run**, rather than binning first and then patching the test.
    Excluding-from-the-test was considered and rejected because it leaves
    the reported ``bin_signal_means``/``bin_error_rates`` internally
    inconsistent (two bins claiming the same signal mean, as if they were
    meaningfully different sub-ranges) even when the pairwise test between
    them is suppressed -- re-binning keeps every reported bin honestly
    representing a genuinely distinct portion of the signal range.

    Mechanism: start from ``np.array_split``'s exact boundaries (so
    behavior for signals with no ties -- the common case for continuous
    signals like logprob-derived confidence -- is unchanged bit-for-bit),
    then push any boundary that lands inside a tied run forward to the end
    of that run. This can *reduce* the number of bins below the requested
    ``n_bins`` (a tied run spanning what would have been multiple bins
    collapses them into one -- there is no legitimate split point inside
    it), but never increases it and never splits a tie.
    """
    n = len(sorted_signals)
    raw_boundaries = [0]
    for chunk in np.array_split(np.arange(n), n_bins):
        raw_boundaries.append(raw_boundaries[-1] + len(chunk))

    fixed_boundaries = [0]
    for b in raw_boundaries[1:-1]:
        while b < n and sorted_signals[b - 1] == sorted_signals[b]:
            b += 1
        if b > fixed_boundaries[-1]:
            fixed_boundaries.append(b)
    fixed_boundaries.append(n)
    fixed_boundaries = sorted(set(fixed_boundaries))

    return [
        np.arange(fixed_boundaries[i], fixed_boundaries[i + 1])
        for i in range(len(fixed_boundaries) - 1)
    ]


def check_monotonicity(
    signals: np.ndarray,
    correct: np.ndarray,
    n_bins: int | None = None,
    rho_threshold: float = 0.0,
    p_threshold: float = 0.05,
    trend_significance_level: float = 0.1,
) -> MonotonicityCheckResult:
    """Check that higher ``signals`` correlate with a higher rate of ``correct``.

    Two independent checks, both must pass for ``is_monotonic=True``:

    1. **Rank correlation**: Spearman's rho between ``signals`` and
       ``correct`` (as 0/1) must be positive (> ``rho_threshold``) and
       statistically significant (p < ``p_threshold``). This catches
       globally anti-correlated or uncorrelated signals.
    2. **Binned local trend**: examples are split into ``n_bins``
       equal-frequency bins ordered by signal (see ``_tie_safe_bin_indices``
       for why "equal-frequency" is adjusted so no bin boundary ever
       splits a run of identical signal values -- important for coarse or
       discrete signals like low-K self-consistency or a discrete judge
       score, where many examples legitimately share one signal value),
       and for every adjacent pair of bins, a one-sided Fisher exact test
       asks whether the *higher*-signal bin has a *significantly higher*
       error rate than the bin below it (a "significant inversion").
       ``is_monotonic`` requires zero significant inversions. This catches
       signals that are correlated on average but locally non-monotone
       (e.g. reversed in one sub-range) -- exactly the failure mode the
       project spec calls out as the hardest, most important part of this
       project for LLM-judge-style scores.

       Testing significance per pair (rather than a fixed fraction of
       *numerically* inverted bins) matters in practice: bin-level error
       rates are noisy proportion estimates, and a fixed-fraction rule is
       either loose enough to miss real local reversals or tight enough to
       false-positive on ordinary sampling noise in genuinely monotonic
       data. Empirically (see
       ``tests/coverage_validation/synthetic/test_negative_controls.py``
       and the calibration notes in docs/architecture.md), this
       significance-based check has a <1% false-positive rate on
       genuinely monotonic synthetic data while still reliably firing on
       anti-correlated and locally-reversed signals once there is enough
       data per bin to have any power to detect the reversal.

    Emits ``MonotonicityWarning`` (does not raise) if either check fails,
    since the arithmetic threshold selection will still run -- the warning
    is what stands between a silently meaningless guarantee and an honest
    one. Callers who want a hard stop should treat the warning as fatal
    (e.g. via ``warnings.filterwarnings("error", category=MonotonicityWarning)``).
    """
    signals = np.asarray(signals, dtype=float)
    correct = np.asarray(correct, dtype=float)
    n = len(signals)
    if n < 2:
        raise ValueError("need at least 2 examples to check monotonicity")

    if n_bins is None:
        # Aim for ~40 examples per bin (empirically enough for the Fisher
        # exact test to have reasonable power without excess noise),
        # capped at 12 bins so very large calibration sets don't spawn an
        # unwieldy number of pairwise tests.
        n_bins = max(2, min(12, n // 40))
    n_bins = max(2, min(n_bins, n))

    rho, pvalue = stats.spearmanr(signals, correct)
    if math.isnan(rho):
        # Degenerate case: zero variance in signal or correct (e.g. every
        # example correct, or every signal identical). Correlation is
        # undefined; treat as failing the correlation check rather than
        # crashing, since "no evidence of monotonicity" is the honest read.
        rho, pvalue = 0.0, 1.0

    order = np.argsort(signals, kind="stable")
    sorted_signals = signals[order]
    sorted_correct = correct[order]
    bin_indices = _tie_safe_bin_indices(sorted_signals, n_bins)

    bin_signal_means = []
    bin_error_rates = []
    bin_error_counts = []  # (n_wrong, n_total) per bin, for the Fisher exact test
    for idx in bin_indices:
        if len(idx) == 0:
            continue
        n_wrong = int((1.0 - sorted_correct[idx]).sum())
        n_total = len(idx)
        bin_signal_means.append(float(sorted_signals[idx].mean()))
        bin_error_rates.append(n_wrong / n_total)
        bin_error_counts.append((n_wrong, n_total))

    n_pairs = max(len(bin_error_rates) - 1, 1)
    inversions = sum(
        1
        for i in range(len(bin_error_rates) - 1)
        if bin_error_rates[i + 1] > bin_error_rates[i]
    )
    inversion_fraction = inversions / n_pairs

    significant_inversions = 0
    for i in range(len(bin_error_counts) - 1):
        wrong_lo, n_lo = bin_error_counts[i]
        wrong_hi, n_hi = bin_error_counts[i + 1]
        if wrong_hi / n_hi <= wrong_lo / n_lo:
            continue
        table = [[wrong_hi, n_hi - wrong_hi], [wrong_lo, n_lo - wrong_lo]]
        _, pair_pvalue = stats.fisher_exact(table, alternative="greater")
        if pair_pvalue < trend_significance_level:
            significant_inversions += 1

    correlation_ok = rho > rho_threshold and pvalue < p_threshold
    trend_ok = significant_inversions == 0
    is_monotonic = correlation_ok and trend_ok

    message = (
        f"Spearman rho={rho:.3f} (p={pvalue:.4f}), "
        f"{significant_inversions} statistically significant local reversal(s) "
        f"across {len(bin_error_rates)} bins (numeric inversion fraction={inversion_fraction:.2f})."
        if not is_monotonic
        else f"Spearman rho={rho:.3f} (p={pvalue:.4f}), 0 significant local reversals across "
        f"{len(bin_error_rates)} bins: monotonic."
    )

    result = MonotonicityCheckResult(
        is_monotonic=is_monotonic,
        spearman_rho=float(rho),
        spearman_pvalue=float(pvalue),
        n_bins=len(bin_error_rates),
        bin_signal_means=bin_signal_means,
        bin_error_rates=bin_error_rates,
        inversion_fraction=inversion_fraction,
        significant_inversions=significant_inversions,
        message=message,
    )

    if not is_monotonic:
        warnings.warn(
            "Monotonicity check failed: higher signal does not reliably "
            "correlate with higher correctness in this calibration set. "
            "The CRC guarantee assumes this holds -- the computed threshold "
            f"will still be produced, but it is not statistically meaningful. {message}",
            MonotonicityWarning,
            stacklevel=2,
        )

    return result


# ---------------------------------------------------------------------------
# 3. Exchangeability (best-effort proxy + plain-language disclaimer)
# ---------------------------------------------------------------------------

EXCHANGEABILITY_ASSUMPTION_TEXT = (
    "assuming the calibration set and live traffic are exchangeable "
    "(i.e. live cases look statistically like a random draw from the same "
    "population the calibration set came from). If the live population "
    "shifts -- a new user segment, a model or prompt upgrade, a new product "
    "area -- this guarantee silently stops holding until you recalibrate "
    "on a fresh labeled batch."
)
"""Plain-language exchangeability disclaimer embedded in every guarantee
string (see ``core.decision``). This is the one assumption DeferGuard
cannot check from the calibration set alone -- see the module docstring."""


@dataclass(frozen=True)
class DistributionShiftResult:
    """Result of comparing two signal distributions as an exchangeability proxy."""

    shifted: bool
    ks_statistic: float
    pvalue: float
    message: str


def check_distribution_shift(
    reference_signals: np.ndarray,
    new_signals: np.ndarray,
    p_threshold: float = 0.01,
) -> DistributionShiftResult:
    """Best-effort proxy check for exchangeability between two signal batches.

    Runs a two-sample Kolmogorov-Smirnov test between ``reference_signals``
    (e.g. the original calibration set) and ``new_signals`` (e.g. a fresh
    recalibration batch, or a live sample). A significant difference
    (p < ``p_threshold``) is evidence *against* exchangeability and emits
    ``DistributionShiftWarning``; a non-significant result is not proof
    *of* exchangeability (KS tests have limited power against many kinds
    of drift, especially with small samples) -- it is only the absence of
    the one signal this check is capable of detecting.
    """
    reference_signals = np.asarray(reference_signals, dtype=float)
    new_signals = np.asarray(new_signals, dtype=float)
    if len(reference_signals) < 2 or len(new_signals) < 2:
        raise ValueError("need at least 2 examples in each batch to compare distributions")

    ks_result = stats.ks_2samp(reference_signals, new_signals)
    shifted = ks_result.pvalue < p_threshold

    message = (
        f"KS statistic={ks_result.statistic:.3f} (p={ks_result.pvalue:.4f}): "
        + (
            "signal distributions differ significantly -- possible exchangeability "
            "violation, consider whether recalibration is warranted."
            if shifted
            else "no significant difference detected (not proof of exchangeability)."
        )
    )

    result = DistributionShiftResult(
        shifted=shifted,
        ks_statistic=float(ks_result.statistic),
        pvalue=float(ks_result.pvalue),
        message=message,
    )

    if shifted:
        warnings.warn(
            f"Distribution shift detected between batches: {message} "
            + EXCHANGEABILITY_ASSUMPTION_TEXT,
            DistributionShiftWarning,
            stacklevel=2,
        )

    return result
