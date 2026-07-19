"""Known-distribution coverage validation (spec section 7.2) -- the project's
core proof.

Ground-truth process: ``signal ~ Uniform(0, 1)``, ``true_prob = 1 - (1 -
signal) ** SHARPNESS`` (correctness concentrates sharply at high signal,
a stand-in for a well-separated real-world confidence signal), and
``correct ~ Bernoulli(true_prob)``. Because the data-generating process is
known exactly, the *true* selective risk at any threshold ``t`` is
computable analytically (not estimated from a finite held-out sample):

    true_risk(t) = E[1 - true_prob | signal >= t]
                 = integral_t^1 (1-x)**SHARPNESS dx / (1 - t)

For each target alpha, this test repeatedly draws a fresh calibration set
(``N_TRIALS`` independent draws), fits a ``Calibrator``, and -- whenever a
threshold is achieved -- evaluates the *exact* true risk at that
threshold. Two things are reported and checked, matching the two
guarantee framings in ``core.risk_control``'s module docstring:

1. **Mean true risk across trials** (a marginal-style number): should not
   exceed alpha by much in aggregate.
2. **P(true risk <= alpha)** (the training-conditional guarantee this
   project actually targets): should be >= 1 - alpha, since the method is
   designed to certify a threshold whose true risk is below alpha with
   probability at least 1-alpha over the calibration draw.

The printed table (run with ``pytest -s`` to see it) is the source for the
coverage table published in the README.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import integrate

from deferguard import Calibrator, CalibrationExample
from deferguard.core.validation import derive_minimum_n

SHARPNESS = 4.0  # well-separated signal: the required, asserted table
HARDER_SHARPNESS = 1.5  # moderately-separated signal: informational table
N_TRIALS = 300
ALPHAS = [0.2, 0.1, 0.05, 0.01]
N_MULTIPLIER = 1.3  # headroom over the bare derive_minimum_n floor


def _make_calibration_set(n: int, seed: int, sharpness: float) -> list[CalibrationExample]:
    rng = np.random.default_rng(seed)
    signal = rng.uniform(0.0, 1.0, n)
    true_prob = 1.0 - (1.0 - signal) ** sharpness
    correct = rng.uniform(0.0, 1.0, n) < true_prob
    return [
        CalibrationExample(signal=float(s), correct=bool(c))
        for s, c in zip(signal, correct)
    ]


def _true_selective_risk(threshold: float, sharpness: float) -> float:
    """Exact E[1 - true_prob | signal >= threshold] for this process."""
    if threshold >= 1.0:
        return 0.0
    numerator, _ = integrate.quad(lambda x: (1.0 - x) ** sharpness, threshold, 1.0)
    return numerator / (1.0 - threshold)


def _run_scenario(alpha: float, n: int, n_trials: int, sharpness: float) -> dict:
    true_risks = []
    n_achieved = 0
    for seed in range(n_trials):
        calibrator = Calibrator(alpha=alpha)
        examples = _make_calibration_set(n, seed, sharpness)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calibrator.fit(examples)
        if not calibrator.achieved:
            continue
        n_achieved += 1
        true_risks.append(_true_selective_risk(calibrator.threshold, sharpness))

    true_risks_arr = np.array(true_risks)
    return {
        "alpha": alpha,
        "n": n,
        "n_achieved": n_achieved,
        "n_trials": n_trials,
        "mean_true_risk": float(true_risks_arr.mean()) if len(true_risks_arr) else float("nan"),
        "p_covered": float((true_risks_arr <= alpha).mean()) if len(true_risks_arr) else float("nan"),
    }


@pytest.fixture(scope="module")
def coverage_table() -> list[dict]:
    rows = []
    for alpha in ALPHAS:
        n = math.ceil(derive_minimum_n(alpha) * N_MULTIPLIER)
        rows.append(_run_scenario(alpha, n, N_TRIALS, SHARPNESS))
    return rows


def _print_table(rows: list[dict]) -> None:
    print("\n\n| alpha | n (calib.) | achieved | mean true risk | P(true risk <= alpha) | target 1-alpha | pass |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        # Wilson-ish lenient tolerance for Monte Carlo noise at N_TRIALS draws.
        tol = 3 * math.sqrt(row["alpha"] * (1 - row["alpha"]) / row["n_trials"])
        target = 1 - row["alpha"]
        passed = row["p_covered"] >= target - tol
        print(
            f"| {row['alpha']} | {row['n']} | {row['n_achieved']}/{row['n_trials']} "
            f"| {row['mean_true_risk']:.4f} | {row['p_covered']:.3f} | {target:.3f} "
            f"| {'PASS' if passed else 'FAIL'} |"
        )
    print()


class TestKnownDistributionCoverage:
    def test_coverage_table(self, coverage_table: list[dict]) -> None:
        _print_table(coverage_table)
        for row in coverage_table:
            # Sanity: the achievability rate should be high for this
            # well-separated signal at N_MULTIPLIER headroom -- if it
            # collapses, the scenario/multiplier needs revisiting, not the
            # coverage claim itself.
            assert row["n_achieved"] / row["n_trials"] >= 0.8, (
                f"alpha={row['alpha']}: only {row['n_achieved']}/{row['n_trials']} trials "
                "achieved a threshold -- too few to say anything about coverage."
            )

            tol = 3 * math.sqrt(row["alpha"] * (1 - row["alpha"]) / row["n_trials"])
            target = 1 - row["alpha"]
            assert row["p_covered"] >= target - tol, (
                f"alpha={row['alpha']}: P(true risk <= alpha) = {row['p_covered']:.3f}, "
                f"expected >= {target:.3f} (tolerance {tol:.3f}) for the training-conditional "
                "guarantee to hold empirically."
            )

            # Marginal sanity check: mean true risk shouldn't be wildly
            # above alpha either (this method is intentionally
            # conservative, so well below is expected and fine).
            assert row["mean_true_risk"] <= row["alpha"] * 1.5, (
                f"alpha={row['alpha']}: mean true risk {row['mean_true_risk']:.4f} is "
                "surprisingly far above the target even accounting for conservatism."
            )

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_each_alpha_individually(self, alpha: float) -> None:
        """Same check as test_coverage_table but isolated per alpha, so a
        single alpha's regression doesn't hide behind an aggregate pass."""
        n = math.ceil(derive_minimum_n(alpha) * N_MULTIPLIER)
        row = _run_scenario(alpha, n, N_TRIALS, SHARPNESS)
        tol = 3 * math.sqrt(alpha * (1 - alpha) / N_TRIALS)
        target = 1 - alpha
        assert row["n_achieved"] / row["n_trials"] >= 0.8
        assert row["p_covered"] >= target - tol


# ---------------------------------------------------------------------------
# Informational: a harder, moderately-separated signal
# ---------------------------------------------------------------------------
# The well-separated table above shows near-trivial mean true risk (~0),
# which is honest but doesn't demonstrate the bound is *tight* anywhere.
# This scenario uses a less separated signal (SHARPNESS=1.5) so achieved
# thresholds sit closer to the alpha boundary -- a more convincing check
# that the method isn't just conservative by accident. alpha=0.01 is
# excluded here: even at 3x derive_minimum_n's headroom, this harder
# signal's achievability collapses (fewer than 25% of trials succeed) --
# that's expected and correctly conservative behavior, not a bug, but it
# isn't a usable data point for a coverage table. See docs/architecture.md.
HARDER_ALPHAS = [0.2, 0.1, 0.05]
HARDER_N_MULTIPLIER = 3.0
HARDER_N_TRIALS = 200


@pytest.fixture(scope="module")
def harder_coverage_table() -> list[dict]:
    rows = []
    for alpha in HARDER_ALPHAS:
        n = math.ceil(derive_minimum_n(alpha) * HARDER_N_MULTIPLIER)
        rows.append(_run_scenario(alpha, n, HARDER_N_TRIALS, HARDER_SHARPNESS))
    return rows


class TestHarderSignalCoverage:
    def test_coverage_holds_on_moderately_separated_signal(
        self, harder_coverage_table: list[dict]
    ) -> None:
        _print_table(harder_coverage_table)
        for row in harder_coverage_table:
            if row["n_achieved"] == 0:
                continue  # nothing to check; achievability itself is informational here
            tol = 3 * math.sqrt(row["alpha"] * (1 - row["alpha"]) / row["n_trials"])
            target = 1 - row["alpha"]
            assert row["p_covered"] >= target - tol, (
                f"alpha={row['alpha']} (harder signal): P(true risk <= alpha) = "
                f"{row['p_covered']:.3f}, expected >= {target:.3f}."
            )
