# Choosing a confidence signal

DeferGuard doesn't produce a confidence signal — it consumes whatever your system
already has. This document is about picking (or checking) a signal that the
calibration procedure can actually work with.

## The one property that matters: monotonicity

Everything else is secondary to this: **higher signal must genuinely correlate with a
higher rate of correctness.** This is the assumption `core.validation.check_monotonicity`
checks automatically on every `fit()` call, and it's called out in the project's own
build notes as "the hardest and most important part of this project" — not a
formality.

A signal can be monotonic *on average* and still fail locally: an LLM-judge score,
for instance, might correlate well with correctness in general but be systematically
miscalibrated in one sub-range (e.g. overconfident on a specific category of
question). `check_monotonicity` looks for both — a global rank correlation (Spearman)
and a per-region statistical test for local reversals — precisely because raw
LLM-judge scores are a common example of a signal that's "roughly right on average"
while still violating monotonicity somewhere in its range.

If you get a `MonotonicityWarning`, don't suppress it — read
`docs/understanding_the_guarantee.md`'s section on what it means, and investigate the
signal before trusting a threshold derived from it.

## Signals that tend to work well

- **Self-consistency / sampling agreement**: generate `k` independent completions,
  use the fraction that agree with the majority (or the majority's own confidence) as
  the signal. Tends to be well-behaved because more agreement really does mean more
  reliable output, across a wide range of tasks.
- **Token logprobs / sequence probability**: the model's own probability estimate for
  its output. Often informative but can be poorly calibrated out of the box —
  check monotonicity before trusting it, don't assume it.
- **Retrieval or similarity scores**: for RAG-style systems, how well the retrieved
  context matches the query. Useful as a proxy for "does the model actually have the
  information it needs."
- **Ensemble agreement**: the fraction of independent agents/models that agree, or the
  linear-opinion-pool aggregate of their individual verbalized probabilities via
  `signals.EnsembleVoteSignal` (see `examples/multi_agent_ensemble.py` and
  [`docs/signals_and_integrations.md`](signals_and_integrations.md)).
- **A ConformGuard decision score**, if you're already using ConformGuard for
  tool-call accept/abstain decisions — DeferGuard's `decide()` accepts a plain float,
  and `integrations.conformguard_adapter` converts a ConformGuard `WrapResult` /
  `MultiCheckWrapResult` directly (see
  [`docs/signals_and_integrations.md`](signals_and_integrations.md)).

## Common pitfalls

- **Using a raw LLM-judge score without checking it.** These are the signals most
  likely to trip the local-monotonicity check — a judge can be reliable in general and
  still overconfident on a specific slice of inputs.
- **A signal with too little dynamic range.** If your signal only takes a handful of
  distinct values (e.g. a 3-point discrete vote count instead of a continuous score),
  the threshold search has few candidate cut points to work with, which hurts
  achievability at tight `alpha` values even if the signal is otherwise informative.
  Prefer continuous scores over coarse discretizations where you have the choice.
- **Assuming a signal is monotonic because it "should be."** Check it. The whole point
  of `core.validation.check_monotonicity` is that intuition is not enough here — see
  `tests/coverage_validation/synthetic/test_negative_controls.py` for a worked example
  of exactly how badly a broken-monotonicity signal can mislead you.
- **Recalibrating on a different signal without re-checking monotonicity.** If you
  swap in a new judge, a new model version, or a new scoring formula, treat it as a
  new signal — recalibrate and re-examine the monotonicity check, don't assume
  whatever worked before still applies.

## What DeferGuard does *not* need from your signal

- It does not need to be a calibrated probability. A raw score that merely orders
  cases correctly (higher = more likely correct) is enough — the threshold search only
  needs relative ordering plus enough resolution to place a cut point.
- It does not need to come from a model at all. Rule-based scores, heuristic
  confidence estimates, or even a simple similarity metric are all fair game as long
  as they're monotonically informative about correctness.
