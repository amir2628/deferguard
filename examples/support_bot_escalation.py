"""Support-bot escalation: decide whether an AI-drafted ticket reply can be
sent autonomously, or should be routed to a human agent first.

The confidence signal here is deliberately simple -- a self-consistency
score (how often K independent generations of the reply agreed) -- to
keep the example runnable with zero API keys or model calls. Swap it for
any signal your own bot already produces: a logprob, an LLM-judge score,
a retrieval-similarity score, whatever you have.

Run: python examples/support_bot_escalation.py
"""

from __future__ import annotations

import numpy as np

from deferguard import CalibrationExample, Calibrator


def historical_ticket_data(n: int, seed: int = 0):
    """Stand-in for a support team's resolved-ticket history: for each
    past ticket, the bot's self-consistency score at the time, and
    whether a human reviewer later confirmed the auto-sent reply was
    correct."""
    rng = np.random.default_rng(seed)
    self_consistency = rng.uniform(0.0, 1.0, n)
    # Replies the bot was highly self-consistent about are usually right;
    # low-consistency replies are close to a coin flip.
    true_prob_correct = 0.5 + 0.5 * self_consistency**2
    was_correct = rng.uniform(0.0, 1.0, n) < true_prob_correct
    return self_consistency, was_correct


def main() -> None:
    # 1. Calibrate once on historical (signal, correctness) pairs.
    signal, correct = historical_ticket_data(n=1500)
    calibration_set = [
        CalibrationExample(signal=float(s), correct=bool(c))
        for s, c in zip(signal, correct)
    ]

    calibrator = Calibrator(alpha=0.1)  # at most 10% of auto-sent replies are wrong
    calibrator.fit(calibration_set)
    calibrator.save("support_bot_calibration.json")

    print(f"Calibrated threshold: {calibrator.threshold:.3f}")
    print(f"Achieved: {calibrator.achieved} (n={calibrator.n_calibration})")
    print()

    # 2. At runtime, for each new ticket reply, decide act vs escalate.
    incoming_tickets = [
        ("Refund request, clear policy match", 0.97),
        ("Ambiguous billing dispute", 0.55),
        ("Password reset", 0.99),
        ("Complex multi-account merge request", 0.30),
    ]

    for description, self_consistency_score in incoming_tickets:
        decision = calibrator.decide(signal=self_consistency_score)
        if decision.action == "act":
            print(f"[AUTO-SEND] {description} (signal={self_consistency_score})")
        else:
            print(f"[ROUTE TO HUMAN] {description} (signal={self_consistency_score})")

    print()
    print(calibrator.decide(signal=0.9).guarantee)


if __name__ == "__main__":
    main()
