# Signals and integrations (Phase 2)

This document covers the concrete Phase 2 helper classes: how to call them and what
they actually compute. For guidance on *choosing* a good signal in the first place
(monotonicity, common pitfalls), see
[`docs/choosing_a_confidence_signal.md`](choosing_a_confidence_signal.md) — that
document is still the right first read; this one is the API reference for what to do
once you've picked a signal source.

None of this is required to use DeferGuard. `Calibrator.decide()` has always accepted
a plain `float` (since Phase 1) and always will — everything below is optional sugar
for turning a specific kind of raw input into that float.

## Installing

```bash
pip install deferguard[signals]        # LogprobSignal, JudgeScoreSignal, EnsembleVoteSignal
pip install deferguard[conformguard]   # integrations.conformguard_adapter + the conformguard package
```

`deferguard[signals]` currently installs no extra dependencies — `signals/` is pure
computation over values you already have (see below), not a helper that calls a model
API on your behalf. The extra name is reserved for that future, heavier feature rather
than removed, so it won't break for anyone already using it. `deferguard[conformguard]`
does pull in the real `conformguard` package, since the adapter is meant to be used
with actual ConformGuard decision objects.

## `signals.LogprobSignal`

Turns token log-probabilities into a length-normalized confidence signal —
`exp(mean(logprobs))`, the geometric mean per-token probability (closely related to
perplexity). Raw joint probability shrinks exponentially with output length, which
makes it useless for comparing confidence across outputs of different lengths; this
normalization is the standard fix.

```python
from deferguard.signals import LogprobSignal

# from a list of per-token log-probabilities (e.g. an OpenAI/Anthropic-style logprobs field)
signal = LogprobSignal.from_token_logprobs([-0.05, -0.12, -0.01])

# or from a pre-summed total log-probability + token count
signal = LogprobSignal.from_sequence_logprob(total_logprob=-0.9, num_tokens=12)
```

## `signals.JudgeScoreSignal`

A thin, deliberately un-clever wrapper around a raw LLM-judge (or any heuristic)
score — validated, and optionally rescaled into `[0, 1]`. Per
`choosing_a_confidence_signal.md`, DeferGuard doesn't care where a score came from;
this class exists to catch an out-of-range score before it silently corrupts a
calibration set, not to add any algorithm.

```python
from deferguard.signals import JudgeScoreSignal

# a judge that already scores in [0, 1]
signal = JudgeScoreSignal.from_raw_score(0.87)

# a judge that scores on a 1-10 rubric
signal = JudgeScoreSignal.from_scaled_score(8, score_range=(1, 10))

# a judge that scores RISK (lower is more confident) on a 0-10 scale
signal = JudgeScoreSignal.from_scaled_score(2, score_range=(0, 10), higher_is_more_confident=False)
```

## `signals.EnsembleVoteSignal`

Aggregates multiple agents' verbalized probabilities via a **linear opinion pool**,
per Wang, Xie, Wang et al., *"From Debate to Decision: Conformal Social Choice for
Safe Multi-Agent Deliberation"* (2026), Definition 1 (Section 3.3):

```
P_social(y|x) = sum_i w_i * pi_i(y|x),   sum_i w_i = 1
```

where `pi_i` is agent `i`'s own verbalized probability that the answer the ensemble
settled on is correct. The paper's own default — and this class's default — is
uniform weighting (`w_i = 1/N`), which the paper shows empirically differs negligibly
from performance-weighted pooling. See `signals/ensemble.py`'s module docstring for
the full derivation, including what this class deliberately does *not* implement
(the source paper's downstream conformal-prediction-set machinery over a space of
candidate answers — DeferGuard's own core calibrates a single threshold on a single
float per decision, so only the aggregation step is in scope here).

```python
from deferguard.signals import EnsembleVoteSignal

# 3 agents' verbalized confidence in the answer they converged on, uniform weights
signal = EnsembleVoteSignal.aggregate([0.92, 0.88, 0.95])

# custom weights (e.g. by historical per-agent reliability), must sum to 1
signal = EnsembleVoteSignal.aggregate([0.9, 0.5], weights=[0.7, 0.3])
```

See `examples/multi_agent_ensemble.py` for a fuller worked example.

## `integrations.conformguard_adapter`

Converts a [ConformGuard](https://github.com/amir2628/conformguard) decision object
into the plain float `Calibrator.decide()` already accepts. Built against the real
public package (verified by reading its source and round-tripping a real `wrap()`
call, not assumed) — see `conformguard_adapter.py`'s module docstring for the specific
discrepancies found against this project's own earlier assumptions (there is no
`ToolCallGuard` class; the real types are `WrapResult` / `WrapCallResult` and
`MultiCheckWrapResult`).

```python
from conformguard import wrap, calibrate  # your existing ConformGuard setup
from deferguard import Calibrator
from deferguard.integrations import to_signal

wrapped_tool = wrap(my_tool, calibrator=my_conformguard_calibrator, ...)
result = wrapped_tool(**kwargs)

deferguard_calibrator = Calibrator.load("calibration.json")
decision = deferguard_calibrator.decide(signal=to_signal(result))
```

`to_signal` dispatches automatically between a single-check result (`.score`) and a
multi-check result (`.max_score`); use `from_wrap_result` / `from_multi_check_result`
directly if you want to be explicit about which one you're handling. The adapter has
no runtime dependency on the `conformguard` package itself (it duck-types on attribute
presence) — `deferguard[conformguard]` installs the real package alongside it purely
for convenience.

## `telemetry.drift`

Compares the live "act" error rate — once delayed ground truth becomes available —
against the calibrated `alpha` target, and warns (does not recalibrate) when it's
drifted. This is a monitoring signal for the exchangeability problem described in
[`docs/understanding_the_guarantee.md`](understanding_the_guarantee.md): DeferGuard
cannot know on its own when live traffic has stopped matching the calibration set,
but once you have ground truth for some "act" decisions, this module gives you
evidence either way.

```python
from deferguard.telemetry import check_drift, load_act_records, check_drift_from_audit_log

# Option A: you already have (correct/incorrect) outcomes for some "act" decisions
report = check_drift(outcomes=[True, True, False, True, ...], alpha=0.05)
print(report.message, report.drifted)

# Option B: read which decisions were "act" from the audit log, pair with your
# own ground-truth source (in the same order), and check in one call
act_records = load_act_records("audit.jsonl")           # oldest first
outcomes = my_ground_truth_lookup(act_records)           # your own correlation logic
report = check_drift_from_audit_log("audit.jsonl", outcomes)
```

The audit log format (`persistence/audit_log.py`, built in Phase 1 for exactly this)
has no unique per-decision ID, so correlating a logged decision with ground truth that
arrives later is the caller's responsibility — see `telemetry/drift.py`'s module
docstring for why, and `load_act_records`'s docstring for the exact ordering contract.
Getting that correlation wrong produces a wrong drift report; this module does not
(and cannot) verify the correlation itself.

`check_drift` never calls `Calibrator.recalibrate()` — deciding what to do about
detected drift (recalibrate, page someone, just log it) is yours to make.
