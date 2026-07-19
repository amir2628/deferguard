"""Content-moderation pipeline: decide whether an automated moderation
verdict (remove / keep) can be actioned autonomously, or needs a human
moderator to review it first.

The confidence signal here is a toxicity classifier's raw probability
output for whichever verdict it chose. Swap it for whatever score your
own moderation model already produces.

Run: python examples/moderation_pipeline.py
"""

from __future__ import annotations

import numpy as np

from deferguard import CalibrationExample, Calibrator


def historical_moderation_data(n: int, seed: int = 0):
    """Stand-in for a moderation team's audited-decision history: for each
    past auto-moderated post, the classifier's confidence in its own
    verdict, and whether a human auditor later agreed with that verdict."""
    rng = np.random.default_rng(seed)
    classifier_confidence = rng.uniform(0.5, 1.0, n)  # classifier always reports >=0.5 for its chosen class
    # Normalize into [0, 1] for readability in the signal.
    signal = (classifier_confidence - 0.5) * 2.0
    true_prob_correct = 0.7 + 0.3 * signal**0.5
    human_agreed = rng.uniform(0.0, 1.0, n) < true_prob_correct
    return signal, human_agreed


def main() -> None:
    signal, correct = historical_moderation_data(n=2000)
    calibration_set = [
        CalibrationExample(
            signal=float(s), correct=bool(c), metadata={"pipeline": "toxicity-v3"}
        )
        for s, c in zip(signal, correct)
    ]

    # Moderation errors are costly in both directions, so target a tight
    # error rate for autonomous action.
    calibrator = Calibrator(alpha=0.1)
    calibrator.fit(calibration_set)

    print(f"Calibrated threshold: {calibrator.threshold:.3f}")
    print(f"Achieved: {calibrator.achieved} (n={calibrator.n_calibration})")
    if not calibrator.monotonicity_check.is_monotonic:
        print(f"WARNING: {calibrator.monotonicity_check.message}")
    print()

    incoming_posts = [
        ("Textbook spam link, classifier maximally confident", 0.999),
        ("Clear spam link, classifier very confident", 0.95),
        ("Borderline sarcastic comment", 0.40),
        ("Explicit hate speech, high confidence", 0.90),
        ("Ambiguous meme with mixed signals", 0.20),
    ]

    for description, classifier_signal in incoming_posts:
        decision = calibrator.decide(signal=classifier_signal)
        action = "AUTO-ACTION" if decision.action == "act" else "HUMAN REVIEW"
        print(f"[{action}] {description} (signal={classifier_signal})")

    print()
    print(calibrator.decide(signal=0.8).guarantee)


if __name__ == "__main__":
    main()
