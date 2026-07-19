# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added — Phase 1 (core calibration engine + single-signal decisions)
- `Calibrator` implementing a Bonferroni-corrected, simultaneous
  Clopper-Pearson threshold selection over the selective (act-vs-escalate)
  risk, with `.fit()`, `.decide()`, `.recalibrate()`, `.save()`, `.load()`.
  Delivers a training-conditional (high-probability-over-the-calibration-draw)
  guarantee, a deliberate departure from vanilla marginal CRC -- see
  `docs/architecture.md` for why a naive selective-risk port of the
  published CRC formula was tried first, found to under-cover via
  property-based Monte Carlo testing, and replaced.
- `RiskControlMethod` interface with a `ConformalRiskControl` implementation.
- Assumption checks: minimum calibration-set-size guard (re-derived for the
  Bonferroni-Clopper-Pearson method), monotonicity check (Spearman
  correlation + a Fisher-exact-test-based local-reversal check),
  distribution-shift proxy for the exchangeability assumption.
- Local JSON persistence for calibration state and an append-only audit log.
- CLI: `deferguard calibrate`, `deferguard check`, `deferguard audit`,
  `deferguard recommend-alpha`.
- Coverage-validation suite (synthetic known-distribution + negative
  controls) and hypothesis-based property tests.
- Examples: support-bot escalation, moderation pipeline, multi-agent
  ensemble.
- Docs: architecture, understanding-the-guarantee, choosing-a-signal.

### Fixed
- `core/risk_control.py`: `ConformalRiskControl.select_threshold` returned
  on the first search-grid candidate whose bound cleared `alpha` instead of
  scanning the full grid for the largest-act-set passing candidate, as
  documented. Always safe (every grid point is individually valid under the
  union bound), but needlessly conservative -- mean escalation rate at
  `alpha=0.05` dropped from 92.3% to 43.0% on the coverage suite's
  well-separated benchmark once fixed. See `docs/architecture.md`.
- Test suite: audited every test in `tests/unit`, `tests/property`,
  `tests/coverage_validation/synthetic`, `tests/integration`, and
  `tests/coverage_validation/live` for assertions that re-derive an
  "expected" value by mirroring the algorithmic strategy of the code under
  test rather than an independent source -- the exact pattern that let the
  `select_threshold` bug above hide inside its own property test. Found and
  fixed three instances (all in `tests/unit/test_risk_control.py`,
  `tests/unit/test_validation.py`, and `tests/property/test_coverage_property.py`;
  none had actually let a bug through, but all were structurally capable of
  it -- demonstrated concretely for the `recommend_alpha` case by injecting
  a broken implementation and confirming the old test still passed).
  `tests/integration/test_cli.py` and
  `tests/coverage_validation/live/test_real_model_qa.py` audited clean. See
  `docs/architecture.md`.
