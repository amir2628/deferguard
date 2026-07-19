"""Confidence signal derived from token-level log-probabilities.

A raw joint sequence probability (``exp(sum(logprobs))``) shrinks
exponentially with sequence length, making it useless for comparing
confidence across outputs of different lengths -- a correct two-token
answer will always look "less confident" than a wrong one-token answer
under that measure, purely as an artifact of length. The standard fix
(length-normalized log-likelihood, equivalently the geometric mean
per-token probability, closely related to perplexity) is what this module
implements: it is a well-established NLP technique, not a novel method,
so there is no single paper being cited here the way ``core/risk_control.py``
cites Angelopoulos et al. -- see e.g. any standard treatment of perplexity
(exp of the average negative log-likelihood per token) for the identical
underlying quantity, inverted in sign.

This is deliberately a thin, stateless transform, matching the Phase 1
philosophy: DeferGuard's core never needs to know how a signal was
produced (see ``docs/choosing_a_confidence_signal.md``), so this class's
only job is turning "the logprobs my model already gives me" into the
single float ``core.calibrator.Calibrator.decide()`` accepts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


class LogprobSignal:
    """Turns token log-probabilities into a single confidence signal in (0, 1]."""

    @staticmethod
    def from_token_logprobs(logprobs: Sequence[float]) -> float:
        """Length-normalized sequence probability: ``exp(mean(logprobs))``.

        This is the geometric mean of the per-token probabilities -- the
        standard way to compare sequence confidence across outputs of
        different lengths (see module docstring). ``logprobs`` should be
        natural-log token probabilities, e.g. as returned by most LLM
        APIs' ``logprobs`` field (each entry ``<= 0``).
        """
        if len(logprobs) == 0:
            raise ValueError("logprobs must be non-empty")
        for lp in logprobs:
            if lp > 0:
                raise ValueError(
                    f"logprobs must be <= 0 (natural-log probabilities), got {lp}"
                )
        mean_logprob = sum(logprobs) / len(logprobs)
        return math.exp(mean_logprob)

    @staticmethod
    def from_sequence_logprob(total_logprob: float, num_tokens: int) -> float:
        """Same length-normalization, from a pre-summed total log-probability
        and a token count, for APIs that only expose the joint log-probability
        rather than per-token values."""
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}")
        if total_logprob > 0:
            raise ValueError(
                f"total_logprob must be <= 0 (natural-log probability), got {total_logprob}"
            )
        return math.exp(total_logprob / num_tokens)
