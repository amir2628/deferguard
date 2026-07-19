"""Pluggable confidence-signal adapters (Phase 2).

Stub package reserved by the Phase 1 architecture (see
docs/architecture.md). ``LogprobSignal``, ``JudgeScoreSignal``, and
``EnsembleVoteSignal`` land here in Phase 2; ``core.calibrator.Calibrator``
only ever consumes a bare ``float``, so nothing in this package is a
dependency of ``core/``.
"""
