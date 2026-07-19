"""Multi-agent ensemble: decide whether a multi-agent debate's answer can
be accepted autonomously, or needs a human referee.

Full ensemble-aggregation helpers (linear opinion pooling, per the 2026
Conformal Social Choice paper referenced in the project spec) are Phase 2
work (see deferguard.signals). This example shows the intended usage
shape with a manual signal instead: the average of each independent
agent's own confidence in the answer they converged on -- a simple,
common ensemble confidence signal you can compute yourself today, and
pipe into DeferGuard exactly like any other float signal.

Run: python examples/multi_agent_ensemble.py
"""

from __future__ import annotations

import numpy as np

from deferguard import CalibrationExample, Calibrator

N_AGENTS = 5


def historical_debate_data(n: int, seed: int = 0):
    """Stand-in for a multi-agent system's audited-decision history: for
    each past debate, the average of the N_AGENTS agents' individual
    confidence scores in the answer they converged on, and whether that
    answer was later confirmed correct."""
    rng = np.random.default_rng(seed)
    true_prob_correct = rng.uniform(0.0, 1.0, n)
    # Each agent reports a confidence score noisily centered on the true
    # probability of correctness -- the ensemble average is a noisy but
    # informative proxy for it, not identical to it.
    agent_confidences = np.clip(
        true_prob_correct[:, None] + rng.normal(0.0, 0.1, (n, N_AGENTS)), 0.0, 1.0
    )
    signal = agent_confidences.mean(axis=1)
    correct = rng.uniform(0.0, 1.0, n) < true_prob_correct
    return signal, correct


def main() -> None:
    signal, correct = historical_debate_data(n=1500)
    calibration_set = [
        CalibrationExample(signal=float(s), correct=bool(c))
        for s, c in zip(signal, correct)
    ]

    calibrator = Calibrator(alpha=0.15)
    calibrator.fit(calibration_set)

    print(f"Calibrated threshold: {calibrator.threshold:.3f}")
    print(f"Achieved: {calibrator.achieved} (n={calibrator.n_calibration})")
    print()

    # New debates: average of N_AGENTS agents' individual confidence scores.
    incoming_debates = [
        ("Agents unanimously confident", 0.97),
        ("Agents mostly confident, one dissenter", 0.78),
        ("Agents split, low average confidence", 0.45),
    ]

    for description, ensemble_signal in incoming_debates:
        decision = calibrator.decide(signal=ensemble_signal)
        action = "ACCEPT ANSWER" if decision.action == "act" else "ESCALATE TO HUMAN REFEREE"
        print(f"[{action}] {description} (signal={ensemble_signal})")

    print()
    print(calibrator.decide(signal=1.0).guarantee)


if __name__ == "__main__":
    main()
