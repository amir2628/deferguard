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

## Results (easy benchmark)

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

## Harder-benchmark validation

**Why this round exists.** The easy-benchmark results above have a real
limitation: every model's `n_act` came back 160/160 at every alpha. That's
not a bug -- `K=5` self-consistency only produces 6 possible signal values,
and the 160-question benchmark turned out to be easy enough that every
model clustered its signal at the high end -- but it means the calibration
sweep never actually demonstrated DeferGuard doing its real job (splitting
a calibration set into act and escalate cases). This round re-runs the
same methodology with two changes, specifically to produce a realistic
split: `K` raised from 5 to 15 (16 possible signal values instead of 6),
and a new, harder 160-question benchmark.

### What changed, concretely

- **K: 5 → 15.** Checked for real time cost via a live spot-check before
  committing (measured per-call latency on hard-style questions matched
  the easy benchmark's rates, ~0.18-0.53s/call depending on model) --
  estimated ~58 min total across 5 models at K=15, vs. ~19 min at K=5.
- **New question bank**, same 20/40/30/70 category split as the easy
  benchmark (comparable "in kind", not a new category) but harder
  instances: obscure-but-unambiguous general facts (no disputed
  superlatives like "longest river", deliberately excluded), less commonly
  known single-capital countries (Palau, Tuvalu, Kyrgyzstan, ... --
  multi-capital countries like South Africa and Bolivia excluded to avoid
  ambiguous ground truth), less common element symbols (tungsten, antimony,
  iridium, ...), and two-step order-of-operations arithmetic with larger
  operands (e.g. `(37 + 58) * 4`, `119 + 15 * 17`) instead of single-step
  addition/multiplication. Full bank:
  `tests/coverage_validation/live/test_ollama_qa_hard.py`. The original
  `test_ollama_qa.py` and its benchmark are untouched and remain
  independently re-runnable.
- **Correctness-check robustness.** A pre-run spot-check surfaced a real
  risk: `phi4:14b` answered a hard arithmetic question then drifted into
  unrelated hallucinated text afterward (`"304\n\n*** Excerpt data for ID:
  6 ***..."`). The easy benchmark's raw-substring correctness check
  (`correct_answer in majority_answer`) would be vulnerable to a false
  positive if that trailing text happened to contain the target digits
  incidentally. The hard benchmark uses a word-boundary match instead
  (`_contains_answer`, regex `\b...\b`), and additionally computes the
  *naive* substring result alongside the strict one for every question,
  purely to measure whether the two would have disagreed.

### Results (hard benchmark, K=15)

| Model | n | Spearman ρ | p-value | sig. inversions | monotonic? | unique signal values | wall time (2,400 calls) | naive-vs-strict disagreements |
|---|---|---|---|---|---|---|---|---|
| `qwen2.5:7b` | 160 | 0.687 | <0.0001 | 1 | **no** | 13 | 437.4s | 0/160 |
| `llama3.2:3b` | 160 | 0.730 | <0.0001 | 0 | **yes** | 15 | 409.8s | 0/160 |
| `hermes3:8b` | 160 | 0.740 | <0.0001 | 0 | **yes** | 15 | 635.5s | 0/160 |
| `gemma3:4b` | 160 | 0.539 | <0.0001 | 1 | **no** | 11 | 850.2s | 0/160 |
| `phi4:14b` | 160 | 0.355 | 0.000004 | 0 | **yes** | 14 | 1346.0s | 0/160 |

**Correctness-check robustness result: 0/160 disagreements for every
single model, including `phi4:14b`.** The rambling-into-unrelated-text
behavior observed in the pre-run spot-check did not, in this actual run,
produce a case where the naive substring check and the strict
word-boundary check landed on different verdicts. This is reported exactly
as measured -- the concern was real and worth guarding against (the
spot-check evidence for it is genuine), but it did not materialize as an
actual scoring discrepancy across these 800 real calibration examples. A
future round with a benchmark more prone to producing long free-text
completions (rather than this benchmark's short-phrase-instructed answers)
might see this diverge from zero; it didn't here.

### Calibration sweep (hard benchmark, `alpha` in `{0.3, 0.25, 0.2}`)

| Model | alpha=0.3 | alpha=0.25 | alpha=0.2 |
|---|---|---|---|
| `qwen2.5:7b` | threshold=1.00, n_act=105/160, n_escalate=55/160 | threshold=1.00, n_act=105/160, n_escalate=55/160 | **not achieved** |
| `llama3.2:3b` | threshold=0.667, n_act=90/160, n_escalate=70/160 | threshold=0.600, n_act=96/160, n_escalate=64/160 | threshold=1.00, n_act=69/160, n_escalate=91/160 |
| `hermes3:8b` | threshold=0.533, n_act=94/160, n_escalate=66/160 | threshold=0.467, n_act=97/160, n_escalate=63/160 | threshold=0.733, n_act=70/160, n_escalate=90/160 |
| `gemma3:4b` | **not achieved** | **not achieved** | **not achieved** |
| `phi4:14b` | threshold=0.467, n_act=52/160, n_escalate=108/160 | threshold=0.600, n_act=31/160, n_escalate=129/160 | **not achieved** |

Every "not achieved" above is real output of `Calibrator.fit()` --
`InsufficientCalibrationDataError` was not raised (n=160 still clears
`derive_minimum_n` for all three alphas), but the underlying
Clopper-Pearson search found no threshold in `[0, 1]` that certifies the
target risk at that model's actual empirical error distribution. This is
the calibration procedure correctly refusing to manufacture a threshold
that isn't there, not a bug.

### Easy vs. hard, side by side

| Model | ρ (easy) | ρ (hard) | monotonic (easy) | monotonic (hard) | n_act split (easy, all α) | n_act split (hard, α=0.3 / 0.25 / 0.2) |
|---|---|---|---|---|---|---|
| `qwen2.5:7b` | 0.404 | 0.687 | yes | **no** | 160/160 | 105/160 · 105/160 · not achieved |
| `llama3.2:3b` | 0.303 | 0.730 | yes | yes | 160/160 | 90/160 · 96/160 · 69/160 |
| `hermes3:8b` | 0.327 | 0.740 | yes | yes | 160/160 | 94/160 · 97/160 · 70/160 |
| `gemma3:4b` | 0.424 | 0.539 | yes | **no** | 160/160 | not achieved (all three α) |
| `phi4:14b` | **-0.007** | **0.355** | **no** | **yes** | 160/160 (not meaningful) | 52/160 · 31/160 · not achieved |

### Did this achieve the goal? Honestly: mixed, not a blanket success

The goal was to make the calibration sweep produce a realistic act/escalate
split instead of the trivial 160/160-everywhere result. Per model, what
actually happened:

- **`llama3.2:3b` and `hermes3:8b`: clear success.** Both stayed monotonic
  (and with a *higher* rho than on the easy benchmark), and both produced a
  real, threshold-dependent split across all three alphas -- exactly the
  intended outcome.
- **`qwen2.5:7b`: partial success.** A real split did appear at the two
  looser alphas (105/55), but the harder benchmark cost it something the
  easy one didn't: it went from monotonic to **not monotonic** (1
  significant local reversal), and it lost the ability to certify a
  threshold at all at alpha=0.2. Higher rho, worse monotonicity
  classification -- rho alone is not the full picture, which is exactly
  why `check_monotonicity` also checks for local reversals rather than
  reporting rho in isolation.
- **`gemma3:4b`: a regression, not a success.** It went from "monotonic,
  fully calibratable, trivial split" on the easy benchmark to "not
  monotonic, uncalibratable at all three swept alphas" on the hard one.
  This is a real, useful, and somewhat uncomfortable finding: making the
  benchmark harder didn't just reveal a hidden act/escalate split for this
  model -- it revealed that its self-consistency signal doesn't hold up
  well under harder questions at all.
- **`phi4:14b`: the most informative reversal.** This was the one model
  that failed monotonicity on the easy benchmark. On the hard benchmark it
  became monotonic (rho 0.355, p<0.0001, zero significant reversals) and
  produced the single largest, most dramatic real split observed in this
  entire validation (52/108 at alpha=0.3, then 31/129 at alpha=0.25) --
  though it still could not certify a threshold at alpha=0.2. One
  plausible read: self-consistency needs enough task difficulty to produce
  a meaningful *spread* of agreement levels before it can track
  correctness at all for this model -- on the easy benchmark, phi4:14b's
  signal was likely too saturated near 1.0 to carry information. This is a
  plausible explanation grounded in the observed data, not independently
  proven (no further ablation was run to isolate difficulty specifically
  as the cause vs. some other difference between the two benchmarks).

**Overall, honestly:** raising K and difficulty achieved the stated goal
for 2 of 5 models cleanly, partially for a 3rd, and produced a real
regression for a 4th, alongside the single most interesting finding of
the whole exercise (phi4:14b's reversal) on the 5th. This is not a story
of "harder benchmark = better calibration" -- it's evidence that a
model's self-consistency signal quality is itself difficulty-dependent,
in both directions, and that a monotonic signal on one benchmark is not a
guarantee of monotonicity on another. Treat both this document's easy and
hard results as what they are -- two specific, real data points per model
-- not as a general characterization of "how good is self-consistency for
model X."

## What this doesn't cover

- No hosted provider beyond the existing Anthropic-tier live test's
  coverage.
- No signal other than self-consistency -- `LogprobSignal`,
  `JudgeScoreSignal`, and `EnsembleVoteSignal` (Phase 2) are not exercised
  against a real model here.
- No isolation of *why* difficulty flips monotonicity in either direction
  (phi4:14b improving, gemma3:4b regressing) -- the "signal saturation"
  explanation above is plausible and grounded in the observed signal
  distributions (phi4:14b's mean signal dropped from near-saturated on the
  easy benchmark to 0.34 on the hard one), but no controlled ablation
  varying difficulty independently of question category was run to prove
  it's the mechanism rather than correlation.
- No re-run at `K` > 15 to see whether `gemma3:4b`'s hard-benchmark
  calibration failure is a genuine ceiling for this model/benchmark
  combination or would resolve with an even finer-grained signal.
- No investigation into whether the hard benchmark's specific question mix
  (rather than difficulty in general) is driving these per-model
  differences -- a benchmark hard in a different way (e.g. longer required
  reasoning vs. this benchmark's harder-but-still-short-answer questions)
  might produce different per-model outcomes.
