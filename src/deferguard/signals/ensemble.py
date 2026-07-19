"""Linear opinion pool aggregation of multiple agents' verbalized probabilities.

Source
------
Wang, M. F., Xie, H., Wang, G., Gao, A., Yang, G., Li, Z., Qiu, Q. W., Han, F.,
Qiu, H., Huang, Y., Zhu, B., & Woo, J. O. (2026). *From Debate to Decision:
Conformal Social Choice for Safe Multi-Agent Deliberation*. arXiv:2604.07667.

That paper's **Definition 1 (Section 3.3)** defines the "social" pooled
probability of a candidate answer ``y`` given input ``x``, aggregated across
``N`` heterogeneous agents' own verbalized probability distributions
``pi_i(y|x)``, as a linear opinion pool::

    P_social(y|x) = sum_{i=1}^{N} w_i * pi_i(y|x),      subject to sum_i w_i = 1

The paper's own default is **uniform weighting**, ``w_i = 1/N`` for all
``i`` -- described there as "the cleanest assumption-free default", and
justified empirically by showing entropy-based (performance-weighted)
pooling produces a negligible difference (mean absolute coverage delta of
0.4%) on their benchmarks. This module implements exactly that default,
while still accepting caller-supplied weights for anyone who wants to
deviate from it (e.g. to weight agents by known historical reliability).

What this module deliberately does NOT implement
---------------------------------------------------
The source paper builds a full conformal-prediction-set decision layer on
top of ``P_social``: a non-conformity score ``s_nc(x, y) = 1 - P_social(y|x)``
(Definition 2), a split-conformal threshold ``q_hat``, a prediction set
``C(x) = {y : s_nc(x, y) <= q_hat}`` with a marginal coverage guarantee
(Theorem 2), and a hierarchical act/escalate policy keyed on the *size* of
that set (singleton -> act, multiple candidates -> escalate, empty ->
full manual review). That is a different, more general mechanism than
what DeferGuard's Phase 1 core implements -- ``core.calibrator.Calibrator``
calibrates a single monotone threshold on a single float signal per
decision (see ``core/risk_control.py``), not a conformal set over a space
of candidate answers.

``EnsembleVoteSignal`` therefore only implements the *aggregation* step
(Definition 1): given the verbalized probabilities each agent assigned to
whichever single answer the ensemble actually settled on (e.g. the
majority-vote answer), it returns the pooled ``P_social`` for that answer
as a plain float. That float is exactly the kind of signal
``core.calibrator.Calibrator.decide()`` already accepts, and DeferGuard's
own conformal risk control (not the source paper's conformal social choice
machinery) is what turns it into a calibrated act-vs-escalate decision.
This is a narrower, but faithful, use of the paper's own aggregation
formula -- not an approximation of it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


class EnsembleVoteSignal:
    """Aggregate multiple agents' verbalized probabilities via a linear opinion pool."""

    @staticmethod
    def aggregate(
        agent_probabilities: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> float:
        """Compute ``P_social = sum_i w_i * pi_i`` (Definition 1, Sec 3.3).

        Parameters
        ----------
        agent_probabilities:
            Each agent's own verbalized probability (in ``[0, 1]``) that the
            answer the ensemble settled on is correct -- ``pi_i(y|x)`` for
            the fixed ``y`` and ``x`` of this decision, one entry per agent.
        weights:
            Pooling weights ``w_i``, must sum to 1. Defaults to uniform
            weighting ``1/N`` per agent -- the source paper's own default,
            empirically shown there to differ negligibly from
            performance-weighted pooling (see module docstring).
        """
        n = len(agent_probabilities)
        if n == 0:
            raise ValueError("agent_probabilities must be non-empty")
        for p in agent_probabilities:
            if not (0.0 <= p <= 1.0):
                raise ValueError(
                    f"each agent probability must be in [0, 1], got {p}"
                )

        if weights is None:
            weights = [1.0 / n] * n
        else:
            if len(weights) != n:
                raise ValueError(
                    f"weights ({len(weights)}) must match agent_probabilities ({n})"
                )
            total = sum(weights)
            if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"weights must sum to 1, got {total}")

        return float(sum(w * p for w, p in zip(weights, agent_probabilities)))
