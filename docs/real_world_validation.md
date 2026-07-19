# Real-world validation

Same discipline as a failure-injection or coverage-validation suite: report
what was actually run, what the numbers actually were, and what didn't hold
up -- not just a claim that "it works." Every number in this document is
directly observed: a specific command was run against a real, locally
running model, and its output is quoted or summarized from that real run.
Nothing here is illustrative, hypothetical, or recalled from a different
session.

## Scope

- **Inference server:** Ollama `0.32.0`, macOS (Apple M4 Pro, 48 GB unified
  memory), local HTTP API (`/api/generate`), `stream: false`.
- **Models:** five open-weight models pulled and served entirely locally --
  `qwen2.5:7b` (4.7 GB), `llama3.2:3b` (2.0 GB), `hermes3:8b` (4.7 GB),
  `gemma3:4b` (3.3 GB), `phi4:14b` (9.1 GB).
- **What this validates that the synthetic suite and the Anthropic-tier
  live test (`tests/coverage_validation/live/test_real_model_qa.py`)
  cannot:** whether a self-consistency confidence signal behaves like a
  usable, sufficiently monotone signal for real, small, locally-runnable
  models -- not just for one frontier cloud model.
- **What this does not validate:** any hosted provider other than the
  Anthropic-tier live test's existing coverage, any signal other than
  self-consistency (logprob-based or judge-based signals are not exercised
  here), any production-scale traffic pattern, and no model larger than 14B
  (a genuinely large model, e.g. 70B+, was ruled out up front on
  disk/RAM/time grounds and never attempted).
- **Model selection note:** Kimi K2 was considered and dropped before any
  model list was finalized -- confirmed via both Ollama's library page
  (`kimi-k2`: "No models have been pushed") and a direct `ollama pull
  kimi-k2` attempt (`Error: pull model manifest: file does not exist`).
  Independently re-confirmed before the run began.

## Methodology

Self-consistency, the same pattern as the existing Anthropic-tier live
test: for each question, sample `K=5` independent completions
(`temperature=1.0`, `num_predict=20`), take the majority answer via
`collections.Counter`, and derive:

- **signal** = (count of completions agreeing with the majority) / `K`
- **correct** = whether the majority answer contains the expected substring
  (case-insensitive)

**Question bank:** 160 questions total -- the Anthropic-tier test's
original 20 general-knowledge questions (reused verbatim for continuity),
plus 40 world-capital questions, 30 chemical-element-symbol questions, and
70 arithmetic questions (35 addition + 35 multiplication, deterministically
generated via `random.Random(42)`/`random.Random(43)` for exact
reproducibility). Full bank: `tests/coverage_validation/live/test_ollama_qa.py`.

Per model, this produces 160 `(signal, correct)` pairs from 800 real API
calls. Two checks are run on that real data:

1. `core.validation.check_monotonicity` -- Spearman rank correlation
   between signal and correctness, with the same bin-based significant-
   local-reversal check the synthetic suite uses. Reported honestly even
   when poorly monotonic (see phi4:14b, below) -- no hard assertion gates
   on the result.
2. `Calibrator(alpha=X).fit()` for `alpha` in `{0.3, 0.25, 0.2}` (swept
   loosest-to-tightest is misleading -- swept in that literal order, all
   three land well above `derive_minimum_n`'s bare floor for n=160 at
   alpha=0.2, so no headroom-related failures were expected going in, per
   the checkpoint-2 sanity check).

## Results

| Model | n | Spearman ρ | p-value | sig. inversions | monotonic? | wall time (800 calls) |
|---|---|---|---|---|---|---|
| `qwen2.5:7b` | 160 | 0.404 | <0.0001 | 0 | **yes** | 147.3s |
| `llama3.2:3b` | 160 | 0.303 | 0.0001 | 0 | **yes** | 139.1s |
| `hermes3:8b` | 160 | 0.327 | 0.000025 | 0 | **yes** | 161.8s |
| `gemma3:4b` | 160 | 0.424 | <0.0001 | 0 | **yes** | 279.5s |
| `phi4:14b` | 160 | **-0.007** | **0.929** | 0 | **no** | 423.6s |

Four of five models produced a signal that is monotonic by this project's
own definition -- moderate positive Spearman correlation, statistically
significant, with zero significant local reversals across the 4 signal
bins the 5-sample self-consistency granularity produces (0.0, 0.2, 0.4,
0.6, 0.8, 1.0).

**`phi4:14b` did not.** Its self-consistency signal is statistically
indistinguishable from noise with respect to correctness on this benchmark
(ρ = -0.007, p = 0.93 -- nowhere close to significant). `check_monotonicity`
fired its `MonotonicityWarning` as designed:

```
Monotonicity check failed: higher signal does not reliably correlate with
higher correctness in this calibration set. The CRC guarantee assumes this
holds -- the computed threshold will still be produced, but it is not
statistically meaningful. Spearman rho=-0.007 (p=0.9287), 0 statistically
significant local reversal(s) across 4 bins (numeric inversion fraction=0.00).
```

This is reported plainly because it is the real result, not a
configuration mistake -- the same 160-question benchmark, same `K=5`
sampling, same prompt template, and same code path that produced a clean
monotonic signal for the other four models produced this for phi4:14b.
`check_monotonicity` did exactly what it's designed to do here: it caught
a case where self-consistency, as a confidence proxy, does not actually
track correctness for this specific model, and said so instead of silently
producing a threshold that looks calibrated but isn't backed by a real
signal-correctness relationship. See `docs/choosing_a_confidence_signal.md`
for why this project treats that check as load-bearing rather than
advisory.

## Calibration sweep (`alpha` in `{0.3, 0.25, 0.2}`)

All five models "achieved" (produced a certified threshold) at all three
swept alphas -- `derive_minimum_n` had already confirmed n=160 clears the
bare floor for alpha=0.2, so this part of the result was expected going in
and is unremarkable **except** for phi4:14b, where "achieved" is true but
not meaningful (see above -- the threshold is real output of the CRC
procedure, but the procedure's own precondition failed for this model).

| Model | alpha=0.3 threshold | alpha=0.25 threshold | alpha=0.2 threshold | n_act |
|---|---|---|---|---|
| `qwen2.5:7b` | 0.60 | 0.60 | 0.60 | 160/160 |
| `llama3.2:3b` | 0.20 | 0.20 | 0.20 | 160/160 |
| `hermes3:8b` | 0.20 | 0.20 | 0.20 | 160/160 |
| `gemma3:4b` | 0.80 | 0.80 | 0.80 | 160/160 |
| `phi4:14b` | 0.20 | 0.20 | 0.20 | 160/160 (not meaningful -- see above) |

Every model's `n_act` came back 160/160 at every alpha tested -- with
`K=5` self-consistency, the discrete signal has only 6 possible values
(0.0, 0.2, ..., 1.0), and the calibrated threshold in each case landed at
or below the lowest signal value actually observed in that model's own
run, putting every calibration example on the "act" side of its own
threshold. This is a real property of this specific benchmark/model
combination at `n=160`, not a general claim about self-consistency
thresholds -- a benchmark with a wider spread of question difficulty would
be expected to produce more separation.

Representative guarantee text, `qwen2.5:7b` at `alpha=0.2` (all five
guarantee strings follow the same template; only the percentages and `n`
differ):

> With probability at least 80.0% over this calibration draw, at most 20.0%
> of ACT decisions are wrong, assuming the calibration set and live traffic
> are exchangeable (i.e. live cases look statistically like a random draw
> from the same population the calibration set came from). If the live
> population shifts -- a new user segment, a model or prompt upgrade, a new
> product area -- this guarantee silently stops holding until you
> recalibrate on a fresh labeled batch. Calibrated with Conformal Risk
> Control on n=160 examples on 2026-07-19.

## Infrastructure notes (honest color, not swept under the rug)

Pulling the three larger models (`gemma3:4b`, `hermes3:8b`, `phi4:14b`)
concurrently produced real, repeated instability on this network/machine,
independent of DeferGuard's own code:

- `gemma3:4b` failed once at 25% (`net/http: TLS handshake timeout`) and
  had to be retried.
- `hermes3:8b` failed once at 31% with the same TLS handshake timeout,
  and its retry then stalled near 94% (progress crawling to ~29 KB/s with
  a multi-hour ETA) before a manual kill-and-restart against the same
  partially-downloaded blob (Ollama resumes pulls from existing partial
  data) unstuck it.
- `phi4:14b`'s first pull attempt was run with its progress piped through
  `tail -5`, which buffers all output until the process exits -- this made
  a real, healthy download look silent/possibly-stalled for over an hour
  of wall-clock time. It was killed and restarted unpiped purely to regain
  visibility (it had genuinely reached 30% already; the restart resumed
  from that point, it did not restart the download from zero).

None of this affected the validation results above -- every model's data
was collected only after `ollama list` confirmed a clean, complete local
copy, and none of the pull failures or restarts touch the model weights
that were eventually used. It's recorded here because "downloading five
open-weight models reliably" turned out to be a nontrivial part of running
this validation at all, and a reader trying to reproduce this should expect
the same kind of flakiness rather than assume something is wrong with their
own setup if a pull needs a retry.

## What this doesn't cover

- No hosted provider beyond the existing Anthropic-tier live test's
  coverage.
- No signal other than self-consistency -- `LogprobSignal`,
  `JudgeScoreSignal`, and `EnsembleVoteSignal` (Phase 2) are not exercised
  against a real model here.
- No investigation into *why* phi4:14b's self-consistency signal doesn't
  track correctness on this benchmark (e.g. whether it's specific to this
  question mix, this prompt template, or a more general property of the
  model) -- that would be a reasonable next round, following the same
  "state what's confirmed vs. inferred" discipline as this document.
- No re-run at a larger `K` (more samples per question) to see whether
  phi4:14b's signal becomes monotonic with a finer-grained signal --
  plausible, but not tested.
