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
| `qwen2.5:7b` | 160 | 0.687 | <0.0001 | 1* | **no*** | 13 | 437.4s | 0/160 |
| `llama3.2:3b` | 160 | 0.730 | <0.0001 | 0 | **yes** | 15 | 409.8s | 0/160 |
| `hermes3:8b` | 160 | 0.740 | <0.0001 | 0 | **yes** | 15 | 635.5s | 0/160 |
| `gemma3:4b` | 160 | 0.539 | <0.0001 | 1* | **no*** | 11 | 850.2s | 0/160 |
| `phi4:14b` | 160 | 0.355 | 0.000004 | 0 | **yes** | 14 | 1346.0s | 0/160 |

\* As originally computed, and left as-is here as a faithful record of
what that run actually produced. `check_monotonicity` has since been
fixed (see the dedicated section below) to no longer flag a bin-boundary
tie artifact as a real reversal -- **recomputing on this same run's
persisted raw data through the fixed function gives `qwen2.5:7b`:
`significant_inversions=0`, `is_monotonic=True`; `gemma3:4b`:
`significant_inversions=0`, `is_monotonic=True`.** The "Did this achieve
the goal" verdicts below use the corrected values, not the numbers in
this table.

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
| `qwen2.5:7b` | 0.404 | 0.687 | yes | **yes** (post-fix; see below) | 160/160 | 105/160 · 105/160 · not achieved |
| `llama3.2:3b` | 0.303 | 0.730 | yes | yes | 160/160 | 90/160 · 96/160 · 69/160 |
| `hermes3:8b` | 0.327 | 0.740 | yes | yes | 160/160 | 94/160 · 97/160 · 70/160 |
| `gemma3:4b` | 0.424 | 0.539 | yes | **yes** (post-fix; see below) | 160/160 | not achieved (all three α) |
| `phi4:14b` | **-0.007** | **0.355** | **no** | **yes** | 160/160 (not meaningful) | 52/160 · 31/160 · not achieved |

`qwen2.5:7b` and `gemma3:4b`'s "monotonic (hard)" values are the
post-fix, corrected result (see the tie-artifact section immediately
below) -- the run originally reported both as "no", which turned out to
be a false negative caused by a `check_monotonicity` bug this validation
work found and fixed, not a genuine property of either model's signal.

### The `qwen2.5:7b` / `gemma3:4b` reversal, mechanism confirmed: a bin-boundary tie artifact, not a real trend break

Both models' `significant_inversions=1` was initially reported without the
underlying per-bin data -- the test only printed summary statistics, and
the raw per-question data was discarded once the pytest process exited.
`check_monotonicity` (`core/validation.py`) computes `bin_signal_means`
and `bin_error_rates` internally but the original test run never printed
them. This was a real gap: a follow-up question about *why* the reversal
happened could not be answered from anything on disk, and needed a
**targeted re-run** (just these 2 models, ~22 min) with the test file
instrumented to print the full per-bin breakdown and persist raw
per-question data to `tests/coverage_validation/live/results/*.json`
(git-ignored, regenerable) -- now a standing practice for this file (see
its module docstring) so this gap can't recur silently.

With that data in hand, the mechanism is unambiguous for both models.
`check_monotonicity` splits n=160 into 4 equal-frequency bins of 40 via a
stable sort on signal value. For both `qwen2.5:7b` and `gemma3:4b`, **bins
2 and 3 -- the exact pair the significant-inversion test flagged -- are
each composed of 40 examples that all have `signal=1.0`** (confirmed
directly against the persisted raw data, not inferred):

| Model | bin 2 (all signal=1.0) | bin 3 (all signal=1.0) |
|---|---|---|
| `qwen2.5:7b` | error_rate=0.025 (1/40 wrong) | error_rate=0.225 (9/40 wrong) |
| `gemma3:4b` | error_rate=0.025 (1/40 wrong) | error_rate=0.625 (25/40 wrong) |

Since both bins have the *identical* signal value, there is no ordinal
signal difference between them for a threshold-based decision to act on --
a threshold anywhere near 1.0 treats every example in both bins
identically. The "reversal" the Fisher exact test detects is comparing two
arbitrary sub-groups of the same tied value, split purely by each
example's position in the benchmark's question list (general →
capitals → elements → arithmetic), which is what the stable sort falls
back to for ties. **Verdict: this is a bin-boundary tie-splitting
artifact, not a real local trend break in the confidence signal.**

That said, the *reason* the two arbitrary halves have different real error
rates isn't noise, and is worth reporting in its own right. Pulling the
actual wrong questions from each bin (persisted raw data,
`tests/coverage_validation/live/results/`):

- `qwen2.5:7b` bin 2's one wrong answer: a capital ("What is the capital
  of Cameroon?"). Bin 3's nine wrong answers: **all nine** are two-step
  arithmetic-hard questions (e.g. `(34 + 34) * 4`, `268 + 3 * 4`).
- `gemma3:4b` bin 2's one wrong answer: the same Cameroon capital question.
  Bin 3's twenty-five wrong answers: **all twenty-five** are two-step
  arithmetic-hard questions.

So the real, substantive finding underneath the artifact: both models
reach **full (15/15) self-consistency while being wrong** disproportionately
on the multi-step arithmetic-hard questions -- they aren't wavering or
uncertain on these, they confidently and consistently compute the *same
wrong number* every single sample. Self-consistency as a signal is blind
to this specific failure mode (a systematic computational error, not
genuine uncertainty) by construction -- agreement-based signals only catch
cases where the model's own answers vary, and a reliably-wrong arithmetic
procedure produces zero variance. This is a real, useful characterization
of self-consistency's blind spot, distinct from (and more informative
than) the "not monotonic" summary verdict alone -- the tie-splitting
artifact happened to surface it, but the underlying phenomenon it
surfaced is genuine.

**This finding led to a real fix, not just a documented quirk.** The
tie-boundary artifact identified above is a general limitation of
`core.validation.check_monotonicity`, not something specific to this one
dataset -- any sufficiently coarse or discrete signal (low-`K`
self-consistency, a discrete judge rubric, anything with limited
resolution) can produce the same false-positive local reversal whenever
enough examples share one signal value that a naive equal-frequency bin
boundary happens to fall inside the tied block. `check_monotonicity` now
re-bins around tied signal values -- a bin boundary is never allowed to
split a run of identical signal values, merging what would have been
multiple bins into one where necessary -- rather than the previous strict
equal-frequency split. See `core/validation.py`'s `_tie_safe_bin_indices`
for the exact mechanism and the design reasoning for why re-binning was
chosen over the alternative (excluding tied-boundary pairs from the
reversal test specifically), and
`tests/unit/test_validation.py::TestCheckMonotonicity::test_tied_signal_block_split_across_bins_is_not_a_false_reversal`
for a synthetic reproduction of this exact mechanism (confirmed to
falsely trip the old naive binning at Fisher-exact p=0.013, and confirmed
fixed) plus a paired positive control
(`test_genuine_reversal_alongside_harmless_ties_is_still_caught`) proving
the fix doesn't suppress real local reversals, only tied-value false
positives.

Beyond the synthetic test, the fix was also directly confirmed against
this document's own real data: `qwen2.5:7b`'s and `gemma3:4b`'s raw
per-question results from this exact run, already persisted at
`tests/coverage_validation/live/results/{qwen2.5_7b,gemma3_4b}_hard.json`,
were re-run through the fixed `check_monotonicity` (no live model calls
needed -- the raw signals/correctness were already on disk). Result: both
models flip from `is_monotonic=False` to `is_monotonic=True`
(`significant_inversions` 1 -> 0 for both, bins collapsed from 4 to 2 for
both), confirming the original "not monotonic" verdict for these two
models was itself the bug, not a genuine property of their signals. The
"Easy vs. hard, side by side" and "Did this achieve the goal" sections
below use this corrected result.

### Did this achieve the goal? Honestly: mixed, not a blanket success

The goal was to make the calibration sweep produce a realistic act/escalate
split instead of the trivial 160/160-everywhere result. Per model, what
actually happened:

- **`llama3.2:3b` and `hermes3:8b`: clear success.** Both stayed monotonic
  (and with a *higher* rho than on the easy benchmark), and both produced a
  real, threshold-dependent split across all three alphas -- exactly the
  intended outcome.
- **`qwen2.5:7b`: success, with one real limit.** A real split appeared at
  the two looser alphas (105/55). The originally-reported loss of
  monotonicity turned out to be the `check_monotonicity` bin-boundary tie
  bug documented above, not a genuine property of this model's signal --
  recomputed correctly, `qwen2.5:7b` **is** monotonic on the hard
  benchmark (higher rho than the easy benchmark, too: 0.687 vs 0.404). The
  one finding that survives correction and is real: it still could not
  certify a threshold at alpha=0.2, a genuine calibration limit at that
  target, independent of the monotonicity question.
- **`gemma3:4b`: a real, narrower regression than first reported.** Like
  `qwen2.5:7b`, the "not monotonic" verdict was the same bin-boundary tie
  bug, not real -- recomputed correctly, `gemma3:4b` **is** monotonic on
  the hard benchmark. What's still a genuine, standing regression: it
  failed to certify a threshold at **any** of the three swept alphas, a
  real calibration failure with a real (if now better-understood) cause
  -- making the benchmark harder didn't just reveal a hidden act/escalate
  split for this model, it revealed that its self-consistency signal,
  while directionally monotonic, doesn't carry enough separation to
  certify a threshold at the risk levels tested here. This is a
  calibration-only finding, not a monotonicity one.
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

**Overall, honestly (using the corrected monotonicity results):** raising
K and difficulty achieved the stated goal -- a real, threshold-dependent
act/escalate split, with monotonicity intact -- for 3 of 5 models
(`llama3.2:3b`, `hermes3:8b`, and, once the bin-boundary tie bug is
corrected for, `qwen2.5:7b`); `qwen2.5:7b` alone still hits a real
calibration ceiling at the tightest alpha tested. `gemma3:4b` is monotonic
too, post-correction, but is the one model where the harder benchmark
produced a genuine calibration regression -- it can't certify a threshold
at any of the three swept alphas, a real and narrower-than-originally-
reported finding, not a monotonicity problem. `phi4:14b` remains the
single most interesting result of the whole exercise, reversing from
not-monotonic on the easy benchmark to cleanly monotonic on the hard one.
This is not a story of "harder benchmark = better calibration" -- it's
evidence that a model's self-consistency signal quality is itself
difficulty-dependent (phi4:14b improved, gemma3:4b's calibratability
didn't), and that a monotonic signal on one benchmark is not a guarantee
of monotonicity on another. It's also a direct demonstration of why this
document's own testing discipline (persist raw data, verify mechanisms,
don't trust a summary statistic in isolation) matters in practice: the
first-reported "2 models lost monotonicity" headline was itself wrong,
and only caught because the underlying data was investigated rather than
taken at face value. Treat both this document's easy and hard results as
what they are -- two specific, real data points per model -- not as a
general characterization of "how good is self-consistency for model X."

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
