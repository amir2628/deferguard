"""Pluggable confidence-signal adapters (Phase 2).

``LogprobSignal``, ``JudgeScoreSignal``, and ``EnsembleVoteSignal`` each turn
a domain-specific input (token logprobs, a raw judge score, multiple agents'
verbalized probabilities) into the single ``float`` that
``core.calibrator.Calibrator.decide()`` already accepted since Phase 1.
Nothing in ``core/`` imports this package -- see docs/architecture.md for
the dependency-direction rule this preserves.
"""

from deferguard.signals.ensemble import EnsembleVoteSignal
from deferguard.signals.judge import JudgeScoreSignal
from deferguard.signals.logprob import LogprobSignal

__all__ = ["LogprobSignal", "JudgeScoreSignal", "EnsembleVoteSignal"]
