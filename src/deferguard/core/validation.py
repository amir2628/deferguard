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
Empirically checked (not just asserted) in
``tests/coverage_validation/synthetic/test_known_distribution.py``: at
this multiplier, the smallest calibration sets the guard admits still show
empirical coverage tracking the target alpha across all tested alpha
values, and shrinking it below ~5 measurably starts to undercover on the
project's synthetic benchmark. See docs/architecture.md for the recorded
result of that check.
"""


def derive_minimum_n(alpha: float, safety_multiplier: float = DEFAULT_SAFETY_MULTIPLIER) -> int:
    """Derive the minimum calibration-set size for a meaningful guarantee at ``alpha``.

    Derivation
    ----------
    From ``core.risk_control``, the finite-sample-corrected selective risk
    at a threshold with ``m`` acted-on calibration examples and ``k`` wrong
    among them is::

        R_hat_corrected = (m / (m+1)) * (k/m) + 1 / (m+1)

    The best case is ``k=0`` (every acted-on example was correct), which
    gives the *lowest possible* corrected risk achievable with ``m``
    acted-on examples::

        R_hat_corrected_min(m) = 1 / (m+1)

    If ``1/(m+1)`` is already close to ``alpha``, the correction term alone
    consumes most or all of the risk budget, leaving no room to certify any
    real-world error rate below it -- the "guarantee" degenerates into
    "we had too little data to say anything, so we said the trivial thing
    the math allows." To require the correction term leaves genuine
    headroom, we ask for it to consume at most ``1 / safety_multiplier`` of
    the alpha budget::

        1 / (m + 1) <= alpha / safety_multiplier
        m >= safety_multiplier / alpha - 1

    Since the acted-on subset size ``m`` can be at most the total
    calibration size ``n`` (``m == n`` only when nothing is escalated),
    requiring ``n`` itself to clear this bar is a *necessary* (not
    sufficient) precondition for any threshold to have a chance at real
    headroom. We round up to the nearest whole example and use the
    slightly simpler, slightly more conservative form

        n_min = ceil(1/alpha) * safety_multiplier

    which is >= the tight bound above for every alpha in (0, 1) and
    ``safety_multiplier`` >= 1, and gives round, easy-to-communicate
    numbers (e.g. n_min=200 at alpha=0.05, n_min=1000 at alpha=0.01, with
    the default multiplier of 10).

    ``safety_multiplier`` is the one constant in this derivation that is
    a judgment call rather than a mathematical necessity -- the spec calls
    for it to be validated empirically rather than picked by feel, which is
    what ``tests/coverage_validation/synthetic/test_known_distribution.py``
    does (see ``DEFAULT_SAFETY_MULTIPLIER``'s docstring for the result).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if safety_multiplier < 1.0:
        raise ValueError(f"safety_multiplier must be >= 1, got {safety_multiplier}")
    return math.ceil(math.ceil(1.0 / alpha) * safety_multiplier)


def check_minimum_n(
    n: int, alpha: float, safety_multiplier: float = DEFAULT_SAFETY_MULTIPLIER
) -> None:
    """Raise ``InsufficientCalibrationDataError`` if ``n`` is too small for ``alpha``.

    Also suggests, in the error message, the loosest alpha this many
    examples *would* support (the inverse of ``derive_minimum_n``), so the
    caller gets an actionable next step instead of a bare failure.
    """
    n_min = derive_minimum_n(alpha, safety_multiplier)
    if n < n_min:
        tightest_alpha = recommend_alpha(n, safety_multiplier)
        raise InsufficientCalibrationDataError(
            f"Calibration set has n={n} examples, but alpha={alpha} requires "
            f"at least n={n_min} (derived as ceil(1/alpha) * {safety_multiplier:g}; "
            "see core.validation.derive_minimum_n for the derivation). "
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

    Inverting ``n_min = ceil(1/alpha) * safety_multiplier``: writing
    ``c = ceil(1/alpha)`` (an integer >= 2, since alpha < 1 forces
    ``1/alpha > 1``), we need the *largest* admissible ``c`` -- larger
    ``c`` means smaller (tighter, more stringent) alpha -- subject to
    ``ceil(c * safety_multiplier) <= n``, i.e. (since ``c`` is an integer)
    ``c <= n / safety_multiplier``. The largest such integer is
    ``c_max = floor(n / safety_multiplier)``, and ``alpha = 1 / c_max``
    satisfies ``ceil(1/alpha) == c_max`` exactly, so it round-trips through
    ``derive_minimum_n``.

    Returns ``None`` if even the loosest guarantee (``c=2``, roughly
    alpha up to ~1) isn't supported, i.e. ``n < 2 * safety_multiplier``.
    """
    if n <= 0:
        return None
    c_max = math.floor(n / safety_multiplier)
    if c_max < 2:
        return None
    return 1.0 / c_max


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
       equal-frequency bins ordered by signal, and for every adjacent pair
       of bins, a one-sided Fisher exact test asks whether the
       *higher*-signal bin has a *significantly higher* error rate than
       the bin below it (a "significant inversion"). ``is_monotonic``
       requires zero significant inversions. This catches signals that
       are correlated on average but locally non-monotone (e.g. reversed
       in one sub-range) -- exactly the failure mode the project spec
       calls out as the hardest, most important part of this project for
       LLM-judge-style scores.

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
    bin_indices = np.array_split(np.arange(n), n_bins)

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
