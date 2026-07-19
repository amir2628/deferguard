# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added — Phase 1 (core calibration engine + single-signal decisions)
- `Calibrator` implementing Conformal Risk Control (CRC), adapted to a
  selective (act-vs-escalate) risk, with `.fit()`, `.decide()`,
  `.recalibrate()`, `.save()`, `.load()`.
- `RiskControlMethod` interface with a `ConformalRiskControl` implementation.
- Assumption checks: minimum calibration-set-size guard, monotonicity check,
  exchangeability-warning helper.
- Local JSON persistence for calibration state and an append-only audit log.
- CLI: `deferguard calibrate`, `deferguard check`, `deferguard audit`,
  `deferguard recommend-alpha`.
- Coverage-validation suite (synthetic known-distribution + negative
  controls) and hypothesis-based property tests.
- Examples: support-bot escalation, moderation pipeline, multi-agent
  ensemble.
- Docs: architecture, understanding-the-guarantee, choosing-a-signal.
