# Architecture

## Module layout

```
src/deferguard/
├── __init__.py             # public API: Calibrator, CalibrationExample, DeferDecision
├── core/
│   ├── calibrator.py       # Calibrator: fit(), decide(), recalibrate(), save()/load()
│   ├── risk_control.py     # RiskControlMethod interface + the CRC implementation
│   ├── decision.py         # CalibrationExample / DeferDecision models + guarantee text
│   └── validation.py       # minimum-n guard, monotonicity check, exchangeability proxy
├── persistence/
│   ├── state_store.py      # calibration state save/load (JSON)
│   └── audit_log.py        # append-only decision log (JSON Lines)
├── signals/                # Phase 2 — stub package, implemented in Phase 2
├── integrations/           # Phase 2 — ConformGuard adapter, stub package
├── telemetry/              # Phase 2/4 — drift monitoring, stub package
└── cli/
    └── main.py              # `deferguard calibrate/check/audit/recommend-alpha`
```

`core/` has no dependency on `signals/`, `integrations/`, or `telemetry/` in either
direction — `Calibrator.decide()` accepts a bare `float`. This is deliberate (spec
section 4.6): Phase 2's signal adapters and the ConformGuard interop layer are thin
converters that produce a float and hand it to `core/`, never the reverse.

## The core algorithm: why it isn't a straight port of published CRC

DeferGuard's Phase 1 core relies on **Conformal Risk Control** (Angelopoulos, Bates,
Fisch, Lei & Schuster, *"Conformal Risk Control"*, ICLR 2024 / arXiv:2208.02814). That
paper's central result selects a threshold

```
lambda_hat = inf{ lambda : (n/(n+1)) * R_hat_n(lambda) + B/(n+1) <= alpha }
```

where `R_hat_n(lambda)` averages a monotone, bounded loss over **all** `n` calibration
points at every candidate `lambda`, and guarantees `E[L_{n+1}(lambda_hat)] <= alpha` —
an *unconditional*, *marginal* statement.

DeferGuard's pitch is a *conditional* one: "at most alpha% of ACT decisions are wrong",
i.e. `P(wrong | act) <= alpha`. The first implementation of `core/risk_control.py`
tried the obvious-looking fix: replace the full-sample average with a selective
average over only the acted-on subgroup at each candidate threshold, applying
Angelopoulos et al.'s exact correction form to that shrinking subgroup instead of the
fixed full sample.

**This was wrong, and the project's own property-based tests caught it before it
shipped.** A Monte Carlo check (thousands of repeated calibration draws against a
known ground-truth process — the same technique the coverage-validation suite uses)
showed real, systematic under-coverage: at `n=250, alpha=0.05` with a
perfectly-calibrated synthetic signal, the mean *true* selective risk at the selected
threshold was ~0.067 against a target of 0.05, consistently across hundreds of
trials (a pooled binomial test rejected "true risk <= 0.05" at p < 1e-13 — not
attributable to single-draw variance). The reason: Theorem 2.1's proof relies on the
risk being a fixed, symmetric function of *all n* exchangeable calibration points at
every candidate lambda. Swapping in a threshold-dependent, data-selected subgroup
breaks that symmetry — whether a given point is even counted depends on its own
signal value relative to lambda, not just its "slot" among n exchangeable draws.

### What's actually implemented

`core/risk_control.py` implements a **Bonferroni-corrected, simultaneous
Clopper-Pearson bound** over a small, fixed grid of candidate thresholds:

1. Fix `N_GRID_POINTS` (default 6) candidate act-set sizes, log-spaced from a small
   floor up to the full calibration size `n`. This grid is chosen from the signal
   values alone, before looking at correctness — necessary for the union bound below.
2. For each grid point, compute the exact one-sided Clopper-Pearson upper confidence
   bound on the true selective error rate at confidence `1 - alpha/N_GRID_POINTS`.
3. Select the smallest threshold (largest act set) whose bound is `<= alpha`.

A union bound over the `N_GRID_POINTS` individually-valid bounds gives: with
probability `>= 1 - alpha` over the calibration draw, *every* grid candidate's true
risk is simultaneously below its own bound — so whichever threshold gets selected,
its true risk is also `<= alpha`, with that same probability.

This is a deliberately **stronger guarantee type** than vanilla CRC's: a
*training-conditional* (high-probability-over-the-calibration-draw) bound on the
realized threshold, rather than a bound on the risk averaged over hypothetical
re-calibrations. It is arguably the better match for what "at most alpha% of ACT
decisions are wrong" intuitively promises — a statement about *this* calibration —
but it is a harder statistical target and costs more calibration data for a given
`alpha` than the (invalid) naive approach would have suggested. See
`core/validation.py`'s `derive_minimum_n` for the corresponding, re-derived minimum-n
formula, and the README's coverage table for the empirical validation.

`N_GRID_POINTS=6` was chosen via the same Monte Carlo methodology: fewer grid points
means a smaller Bonferroni tax (`alpha/m` is less severe) and more statistical power,
at the cost of coarser threshold resolution. 6 gave a good power/conservatism balance
across the tested alpha range in this project's benchmarks. It's a tuning constant,
not a mathematical necessity, and a reasonable target to revisit if real-world usage
suggests otherwise.

### A second bug: stopping at the first passing grid point, not the best one

Step 3 above ("select the smallest threshold whose bound is `<= alpha`") was correctly
*stated* from the start, but the first implementation didn't actually do it. The
search loop iterated the grid in ascending act-set-size order and `return`ed on the
first candidate whose bound cleared `alpha` — which is the *smallest*, most
conservative passing act-set, not the *largest* one. Those are opposite selection
rules, and the code silently implemented the wrong one for as long as Phase 1's
coverage-validation suite only checked *safety* ("is true risk `<= alpha`") and never
checked *efficiency* ("did we find the most permissive threshold the data actually
supports"). A needlessly conservative-but-safe threshold passes every safety check by
construction, which is exactly why this went unnoticed until it was specifically
looked for.

The bound is not monotone in act-set size, which is what let this hide: with zero
observed errors, more data tightens the Clopper-Pearson bound (in the calibration
set's favor), but each additional lower-signal point also risks adding an error that
loosens it — so a candidate can pass, then fail, then pass again as the act set grows.
Concretely, on a 2000-example well-separated calibration set at `alpha=0.1`, both
`n_act=96` (bound 0.0418) and `n_act=437` (bound 0.0138, tighter *and* larger) passed;
the buggy version returned the first one it found (96) instead of scanning the rest of
the grid for a better one (437). The fix scans every grid candidate and keeps the
largest-act-set passing result rather than returning on the first hit.

This was a real, measured usability problem, not a cosmetic one: on the coverage
suite's well-separated benchmark, mean escalation rate at `alpha=0.05` was 92.3%
before the fix and 43.0% after, for the identical guarantee (`P(true risk <= alpha)`
stayed at 1.000 in both cases across the same trials) — the buggy version was routing
more than twice as many cases to a human as the calibration actually supported. The
regression test for this is
`tests/unit/test_risk_control.py::TestHandComputedThresholds::
test_alpha_0_4_selects_largest_passing_candidate_not_first` (a hand-computed case with
two passing grid candidates) and
`tests/property/test_coverage_property.py::TestCorrectedRiskNeverExceedsAlpha::
test_largest_passing_grid_candidate_is_selected` (the general property, across
hypothesis-generated inputs) — the latter's own reference implementation originally
duplicated the same "first passing" bug, which is *why* it didn't catch this the first
time around: a property test is only as good as the property it actually checks, and
the property that was written ("does the code match this specific search strategy")
was quietly the wrong one, not the property that was intended ("does the code match
the documented largest-act-set strategy"). It was corrected alongside the fix.

### The minimum-n guard

`derive_minimum_n(alpha)` computes the smallest calibration-set size for which the
Bonferroni-Clopper-Pearson procedure has *any* chance of certifying `alpha`, with a
safety margin. The derivation: for a grid candidate with `n_act` acted-on examples and
**zero** observed errors (the best possible case), the exact Clopper-Pearson upper
bound at confidence `1 - alpha/m` is `1 - (alpha/m) ** (1/n_act)`. Setting this `<=
alpha` and solving for `n_act` gives the bare theoretical floor; `derive_minimum_n`
multiplies that floor by a `safety_multiplier` (default 10) to leave real headroom
rather than sitting exactly at the point where even a perfect calibration set could
just barely succeed.

This produced a real, honest surprise during development: the correctly-derived
minimum-n values (e.g. `n=940` at `alpha=0.05`, `n=6370` at `alpha=0.01`) are far
larger than the spec's original illustrative guess (`n=200` at `alpha=0.05`) — a
direct consequence of the guarantee-type correction above, not a separate error. This
is exactly the kind of design assumption the project's own build brief calls out as
something to validate empirically rather than take on faith, and it's why the
coverage-validation suite exists as a first-class artifact rather than a formality.

### What the tests actually prove

- `tests/unit/test_risk_control.py` — hand-computed threshold selections against a
  small, fully worked fixture.
- `tests/property/test_coverage_property.py` — the property tests that caught the bug
  described above, retained as regression coverage: a by-construction invariant
  (`achieved` implies `corrected_risk <= alpha`), a grid-consistency check, and a
  pooled-Monte-Carlo statistical coverage check across hypothesis-generated scenarios.
- `tests/coverage_validation/synthetic/` — the first-class proof: a known-distribution
  table across four alpha values (published in the README), plus mandatory negative
  controls for broken exchangeability and broken monotonicity.

## Persistence and audit trail

`persistence/state_store.py` writes calibration state (threshold, alpha,
n_calibration, achieved, calibrated_at, a SHA-256 hash of the calibration set for
reproducibility, and monotonicity-check summary stats) to a local JSON file — no
network dependency. `persistence/audit_log.py` is an append-only JSON Lines log of
every `decide()` call, built now (Phase 1) even though drift monitoring against it is
Phase 2 work, per the spec's instruction to establish the log format early.

## Extension points reserved for later phases

- `RiskControlMethod` (in `core/risk_control.py`) is an abstract interface so Phase
  3's Learn-Then-Test framework — needed once losses become non-monotone or
  multi-objective (cost + accuracy) — can be added as a second implementation without
  breaking `Calibrator`'s public API.
- `signals/`, `integrations/`, `telemetry/` are stub packages with docstrings
  describing what lands there in Phase 2, kept empty and dependency-free for now.
