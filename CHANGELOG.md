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
