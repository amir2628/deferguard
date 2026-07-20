# Architecture

## Module layout

```
src/deferguard/
├── __init__.py             # public API: Calibrator, CalibrationExample, DeferDecision
├── core/
│   ├── calibrator.py       # Calibrator: fit(), decide(), recalibrate(), save()/load()
│   ├── risk_control.py     # RiskControlMethod interface + the CRC implementation (+ Phase 3 cost-aware search)
│   ├── decision.py         # CalibrationExample / DeferDecision models + guarantee text
│   ├── validation.py       # minimum-n guard, monotonicity check, exchangeability proxy
│   └── group_calibrator.py # Phase 3 — GroupCalibrator (per-group Calibrator composition)
├── persistence/
│   ├── state_store.py      # calibration state save/load (JSON)
│   └── audit_log.py        # append-only decision log (JSON Lines)
├── signals/                # Phase 2 — LogprobSignal, JudgeScoreSignal, EnsembleVoteSignal
├── integrations/           # Phase 2 — conformguard_adapter.py
├── telemetry/              # Phase 2 — drift.py; Phase 4 adds OpenTelemetry export
├── routing/                # Phase 3 — segregativity.py (SegregativityRouter)
└── cli/
    └── main.py              # `deferguard calibrate/check/audit/recommend-alpha`
```

`core/` has no dependency on `signals/`, `integrations/`, `telemetry/`, or `routing/` in
either direction — `Calibrator.decide()` accepts a bare `float`. This is deliberate:
Phase 2's signal adapters and the ConformGuard interop layer are thin converters that
produce a float and hand it to `core/`, never the reverse; Phase 3's
`routing.SegregativityRouter` is a fully separate, optional second-stage decision with
zero code coupling to `core/` at all (see `docs/multi_expert_and_conditional_coverage.md`).
`core.group_calibrator.GroupCalibrator` is the one Phase 3 addition that *does* live in
`core/`, but only as a composition on top of the unmodified, public `Calibrator` class —
it does not modify `core/calibrator.py`'s own class.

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

### A pattern behind both bugs: oracles that mirror the code they check

The "first passing candidate" bug above was caught by a human reading the code and
constructing a concrete counter-example, not by the test suite — and when the fix
landed, it turned out `test_largest_passing_grid_candidate_is_selected`'s own
reference implementation had independently reproduced the *exact same* "stop at first
passing" bug, because that reference implementation was written by mirroring
`select_threshold`'s search strategy rather than deriving the expected answer from
somewhere else. A test built that way can only ever confirm "the code does what the
code does" — it is structurally incapable of catching a bug that lives in the shared
strategy, no matter how many hypothesis-generated inputs it runs.

That prompted a deliberate audit pass over every test in `tests/unit`,
`tests/property`, `tests/coverage_validation/synthetic`, `tests/integration`, and
`tests/coverage_validation/live` (seven files, one at a time), asking of each
assertion: is the expected value hand-derived, drawn from an external closed form, or
computed by an independent method — or does it re-implement the same algorithmic
strategy, or call the same formula, as the code under test? Three more instances of
the pattern turned up, none as severe as the original (none had let an actual bug
through), but all structurally capable of doing so:

- `tests/unit/test_risk_control.py`'s `test_alpha_0_4_selects_largest_passing_candidate_not_first`
  computed its expected Clopper-Pearson bound via a live call to the same
  `scipy.stats.beta.ppf` formula `select_threshold` calls. A parameterization bug in
  that call (swapped success/failure counts, a wrong `+1`/`-k_act` offset) would have
  produced the same wrong number on both sides. Fixed by hardcoding the literal
  constants instead, independently cross-checked via bisection on `scipy.stats.binom.cdf`
  (a different code path implementing the same well-known identity) before being
  pinned down.
- `tests/unit/test_validation.py`'s `TestRecommendAlpha` round-trip test only checked
  that `recommend_alpha`'s output was *feasible*
  (`derive_minimum_n(alpha) <= n`) — which is tautological, since `recommend_alpha`'s
  own bisection search uses that exact inequality as its stopping condition. This was
  demonstrated concretely, not just argued: a `recommend_alpha` that ignores `n`
  entirely and always returns `0.99` passes that check for every `n` in the test's
  list. Fixed by comparing against an independent linear-scan search over the same
  `derive_minimum_n` oracle — a structurally different search algorithm from
  bisection, which does disagree with a broken bisection even though both
  necessarily call the same underlying specification function (there is no
  alternative ground truth for "the inverse of `derive_minimum_n`" other than
  `derive_minimum_n` itself; what has to be independent is *how* it's searched, not
  *that* it's referenced).
- `tests/property/test_coverage_property.py`'s grid-candidate-selection test (the one
  discussed above) still duplicated production's `scipy.stats.beta.ppf` call for the
  per-candidate bound even after its selection logic was corrected. Fixed the same way
  as the first case: an independent binomial-CDF bisection in place of the mirrored
  `beta.ppf` call. That test's grid *construction* (which candidate act-set sizes to
  try) is still intentionally mirrored from production and documented as such in the
  test's own docstring — it is an arbitrary, documented tuning choice
  (`N_GRID_POINTS`), not a fact with an independent source of truth to verify against,
  and it is separately exercised by `test_risk_control.py`'s hand-computed fixture
  tests (which hardcode expected thresholds that only match if the grid construction
  itself is correct for a concrete case).

`tests/integration/test_cli.py` and `tests/coverage_validation/live/test_real_model_qa.py`
were also audited and came back clean: their checks either reflect the test's own
input parameters back (record counts the test itself wrote, config values the test
itself passed on the command line), check exit codes and output-text shape, or rely on
statistical behavior already independently validated elsewhere (e.g. "a well-separated
signal should let `check` pass, a shifted one should make it fail" mirrors the
negative-control pattern from `test_negative_controls.py` without recomputing any
numeric threshold). Nothing in either file re-derives an expected value by
re-implementing part of `core/`.

The general lesson, not just the specific fixes: a test that imports the module under
test and then re-implements a piece of its logic to compute "what the answer should
be" is not testing correctness, it's testing self-consistency, and self-consistency
holds even when both copies are wrong. The check that actually catches this class of
bug is "does the code match a closed-form value, an externally-known formula, or a
fact derivable some other way" — which is why the coverage-validation
suite's use of *analytic* ground truth from a *known* synthetic generative process
(`tests/coverage_validation/synthetic/test_known_distribution.py`'s
`_true_selective_risk`, computed by direct integration of the process the test itself
constructed, with zero reference to anything in `core/`) was already the right pattern
and didn't need to change.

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
larger than an early illustrative estimate used while planning this module (`n=200` at
`alpha=0.05`) — a direct consequence of the guarantee-type correction above, not a
separate error. This is exactly the kind of design assumption that has to be
validated empirically rather than taken on faith, and it's why the coverage-validation
suite exists as a first-class artifact rather than a formality.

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
Phase 2 work — the log format is established early on purpose, so Phase 2 can consume
it without a breaking change.

## Extension points reserved for later phases

- `RiskControlMethod` (in `core/risk_control.py`) is an abstract interface so a second
  implementation can be added without breaking `Calibrator`'s public API. Phase 3 used
  this extensibility for cost-aware calibration (an optional `max_escalation_rate`
  parameter threaded through the existing `ConformalRiskControl`, not a new class — see
  `docs/multi_expert_and_conditional_coverage.md`), not for a Learn-Then-Test
  implementation; LTT (needed for genuinely non-monotone losses) remains a real,
  reserved future use of this same interface, not something Phase 3 built.
- `signals/`, `integrations/`, `telemetry/` (implemented in Phase 2 — see
  `docs/signals_and_integrations.md`) stay dependency-free for the base install:
  none of `LogprobSignal`/`JudgeScoreSignal`/`EnsembleVoteSignal` call a model API,
  and `conformguard_adapter.py` duck-types rather than importing `conformguard` at
  runtime. `telemetry/` still has room for Phase 4's OpenTelemetry span export.
- `routing/` and `core/group_calibrator.py` (implemented in Phase 3 — see
  `docs/multi_expert_and_conditional_coverage.md`) follow the same dependency-free,
  additive discipline: `routing.SegregativityRouter` has no dependency on `core/` at
  all, and `GroupCalibrator` only composes unmodified `Calibrator` instances rather
  than changing `core/calibrator.py`'s own class.
