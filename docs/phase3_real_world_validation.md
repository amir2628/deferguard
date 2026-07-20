# Phase 3 real-world validation

Same discipline as `docs/real_world_validation.md` (Phase 1/2's real-model validation):
report what was actually run, what the numbers actually were, and what didn't hold up --
not a claim that "it works." Every number below is directly observed from a real,
locally-running model or is reused, unmodified, from a real prior run already persisted
on disk (noted explicitly where that's the case).

## Scope

- **Inference server:** same Ollama setup as the Phase 1/2 validation, same machine.
- **Models:** 4 of the original 5 -- `qwen2.5:7b`, `gemma3:4b`, `llama3.2:3b`, `phi4:14b`.
  `hermes3:8b` was dropped: its profile (monotonic on both benchmarks, clean act/escalate
  split, no real failure mode) is nearly identical to `llama3.2:3b`'s, so keeping both
  would have added API-call cost without adding diagnostic range. The 4 kept models span
  the full range already on record: `llama3.2:3b` (clean success baseline), `qwen2.5:7b`
  (partial success, hits a real ceiling at tight alpha), `gemma3:4b` (monotonic but fails
  to certify *any* alpha on the hard benchmark), `phi4:14b` (the dramatic
  not-monotonic-on-easy / monotonic-on-hard reversal, largest real split observed).
- **What this validates that the Phase 1/2 validation didn't:** whether `GroupCalibrator`,
  cost-aware calibration, and `SegregativityRouter` behave as designed against real model
  output, not just synthetic data.
- **Data reuse, stated plainly:** `qwen2.5:7b` and `gemma3:4b`'s hard-benchmark (K=15)
  data for the `GroupCalibrator` and cost-aware sections below is the **exact same raw
  per-question data already persisted** at
  `tests/coverage_validation/live/results/{qwen2.5_7b,gemma3_4b}_hard.json` -- zero fresh
  API calls for these two. **Important, worth stating explicitly:** this persisted file is
  from the *targeted re-run* `docs/real_world_validation.md` describes doing after the
  original run (to capture per-bin data for the tie-artifact investigation) -- not the
  original run whose summary numbers appear in that document's main results tables.
  Ollama sampling uses `temperature=1.0`, so re-running the same benchmark against the
  same model is a genuinely different stochastic draw. Confirmed directly: this file's
  Spearman rho is 0.740 for `qwen2.5:7b` (vs. 0.687 in the original table) and 0.487 for
  `gemma3:4b` (vs. 0.539) -- both still comfortably monotonic, same qualitative story,
  just a different specific sample. This is not a discrepancy or a bug, and before
  reusing the file I checked that DeferGuard's own `select_threshold` logic is
  byte-identical to its pre-Phase-3 version on this data (identical `achieved`/
  `threshold`/`n_act`/`corrected_risk` across a 5-point alpha sweep) -- the refactor for
  cost-aware calibration introduced no regression. This check is a reproducible,
  runnable artifact, not a one-off claim:
  [`scripts/verify_phase3_risk_control_no_regression.py`](../scripts/verify_phase3_risk_control_no_regression.py)
  loads the pre-Phase-3 implementation directly from git history and re-runs the
  comparison against the same in-repo fixture always, plus every real live-run file
  present locally (including `llama3.2:3b`/`phi4:14b` this time, gathered later in this
  same round -- all four models confirmed identical, not just the two mentioned here).
- **Fresh data gathered for this round:** `llama3.2:3b` and `phi4:14b`'s hard-benchmark
  (K=15) raw per-question data (2,400 API calls each, same benchmark and methodology as
  `test_ollama_qa_hard.py`, saved via that file's own `_save_raw_results`), plus a new,
  smaller capture for `SegregativityRouter` (below) across all 4 models.
- **What this doesn't cover:** the same boundaries as the Phase 1/2 document -- no
  hosted provider, no signal other than self-consistency, no model larger than 14B.

## GroupCalibrator: group-blind vs. per-group, on real model data

### Methodology

The hard benchmark (K=15) is used exclusively -- the easy benchmark saturates at
160/160 "act" for every model, so there's no act/escalate split for a per-group
difference to show up in. Rather than the 4 raw question categories (general=20,
capitals=40, elements=30, arithmetic=70 -- checked against `derive_minimum_n` before
proposing anything: the smallest categories can't clear that floor at any alpha
tighter than ~0.55-0.67, not a meaningful target), each model's 160 examples are split
into **2 groups**: `arithmetic` (n=70) and `knowledge` (general+capitals+elements
pooled, n=90). This split is directly motivated by the real finding already on record
in `docs/real_world_validation.md`: `qwen2.5:7b` and `gemma3:4b` were found to reach
full self-consistency while being *systematically, confidently wrong* on multi-step
arithmetic questions -- a distinct failure mode from knowledge-recall questions, and a
real, pre-existing reason to expect these two supergroups might calibrate differently.

Alpha swept over `{0.45, 0.4, 0.35}` -- chosen so both groups clear `derive_minimum_n`
with real headroom at 0.45/0.4 (floors of 50/60), and arithmetic sits exactly at the
bare floor at 0.35 (floor=70, n=70 exactly). For each model and alpha: fit a marginal
(group-blind) `Calibrator` on the full 160 examples, then a `GroupCalibrator` on the
same data, and compare the marginal threshold's **empirical** risk within each subgroup
specifically against alpha (the real-data analog of
`TestGroupBlindCalibrationViolatesPerGroupCoverage` -- no known ground-truth
probability function exists for real data, so this is a single real draw's empirical
subgroup error rate, not a repeated-trial guarantee check).

### Results

**Every one of the 4 models, at every alpha tested, produced the identical pattern:**
the marginal calibrator always reports `achieved=True`, and its threshold's real,
empirical error rate on the arithmetic subgroup specifically is always far above
alpha -- while `GroupCalibrator`'s arithmetic-specific calibrator always honestly
refuses to certify anything (`achieved=False`), rather than reproducing the marginal
calibrator's false certification.

| Model | alpha | Marginal threshold | Marginal n_act | **Arithmetic** empirical risk at marginal threshold | Knowledge empirical risk at marginal threshold | GroupCalibrator arithmetic | GroupCalibrator knowledge |
|---|---|---|---|---|---|---|---|
| `qwen2.5:7b` | 0.45/0.4/0.35 (identical) | 1.000 | 103/160 | **0.5294** (17/70 acted) | 0.0349 (86/90 acted) | **not achieved** | achieved, threshold=0.133, n_act=90/90, risk=0.0667 |
| `gemma3:4b` | 0.45/0.4/0.35 (identical) | 1.000 | 109/160 | **0.8333** (30/70 acted) | 0.0380 (79/90 acted) | **not achieved** | achieved, threshold=0.467, n_act=90/90, risk=0.0556 |
| `llama3.2:3b` | 0.45 | 0.800 | 82/160 | **1.0000** (4/70 acted) | 0.0513 (78/90 acted) | **not achieved** | achieved, threshold=0.200, n_act=90/90, risk=0.0444 |
| `llama3.2:3b` | 0.4/0.35 (identical) | 0.733 | 90/160 | **1.0000** (7/70 acted) | 0.0482 (83/90 acted) | **not achieved** | achieved, threshold=0.200, n_act=90/90, risk=0.0444 |
| `phi4:14b` | 0.45 | 0.067 | 160/160 | **0.8000** (70/70 acted) | 0.0222 (90/90 acted) | **not achieved** | achieved, threshold=0.067, n_act=90/90, risk=0.0222 |
| `phi4:14b` | 0.4/0.35 (identical) | 0.333 | 86/160 | **0.7500** (20/70 acted) | 0.0152 (66/90 acted) | **not achieved** | achieved, threshold=0.067, n_act=90/90, risk=0.0222 |

`llama3.2:3b`'s marginal threshold at alpha=0.45 (0.4 wrong on all 4 acted-on
arithmetic examples) is the most extreme single case: the marginal calibrator
certifies alpha=0.45 (claiming at most 45% of ACT decisions are wrong) while the
arithmetic subgroup it's silently including is wrong **100% of the time** among the
examples it acts on. `GroupCalibrator` never falls for this on any model -- it always
declines to certify arithmetic specifically, which is the honest outcome given real
n=70 and a signal that (per the Phase 1/2 findings) tracks correctness poorly on
exactly this category.

`knowledge`, by contrast, certifies cleanly for every model at a real, low empirical
risk (0.022-0.067) -- consistent with the earlier finding that self-consistency works
reasonably well for knowledge-recall questions and specifically fails on
confidently-wrong arithmetic.

**Honest limitation:** this is one real calibration draw per model, not a repeated
Monte Carlo sweep against a known ground-truth process -- unlike the synthetic negative
control, there's no way to assign a formal "expected violation rate" here. What's
reported is a real, single, honest data point per model, and it happened to be
strikingly consistent across all 4 -- that consistency is itself worth noting, but it
is 4 data points, not a proof that this pattern always holds.

## Cost-aware calibration on real model data

### Methodology

Zero additional API calls -- reuses the exact same 160-example marginal (signal,
correct) datasets gathered above. `alpha`/`max_escalation_rate` combinations were
chosen from each model's already-known natural (budget-free) escalation rate at a
given alpha, not guessed blind:

| Model | alpha | Natural (budget-free) escalation rate | Generous budget tried | Tight budget tried |
|---|---|---|---|---|
| `qwen2.5:7b` | 0.3 | 35.6% (n_act=103/160) | 0.4 | 0.2 |
| `llama3.2:3b` | 0.25 | 40.0% (n_act=96/160) | 0.5 | 0.25 |
| `phi4:14b` | 0.3 | 66.9% (n_act=53/160) | 0.8 | 0.5 |
| `gemma3:4b` | 0.25 | uncertifiable regardless (marginal `achieved=False` already) | 0.5 | 0.25 |

### Results

| Model | Case | Result |
|---|---|---|
| `qwen2.5:7b` | generous (budget=0.4) | **Satisfied.** `achieved=True`, threshold=0.733, escalation=26.2% (actually *lower* than the natural 35.6% -- the budget floor pushed the search to a different, larger-act-set grid candidate that happened to have a tighter corrected risk). |
| `qwen2.5:7b` | tight (budget=0.2) | **Genuine conflict.** `achieved=False`, `conflict=True`, `alpha_only_achieved=True`, `alpha_only_n_act=103` (i.e. alpha=0.3 needs ≥35.6% escalation, budget only allows 20%). Guarantee text: *"Alpha=0.3 was achievable on its own (it would have required escalating 35.6% of examples), but not simultaneously with the 20.0% escalation-rate budget... DeferGuard is escalating everything rather than silently favoring the error-rate target over the budget or vice versa."* |
| `llama3.2:3b` | generous (budget=0.5) | **Satisfied.** `achieved=True`, threshold=0.667, escalation=42.5%. |
| `llama3.2:3b` | tight (budget=0.25) | **Genuine conflict.** `achieved=False`, `conflict=True`, `alpha_only_n_act=96` -- same pattern as `qwen2.5:7b`. |
| `phi4:14b` | generous (budget=0.8) | **Satisfied.** `achieved=True`, threshold=0.333, escalation=46.2%. |
| `phi4:14b` | tight (budget=0.5) | **Predicted conflict that did not materialize -- reported as-is.** I expected a conflict here (natural escalation 66.9% > 50% budget), but the actual result was `achieved=True`, `conflict=False`, escalation=46.2% -- *identical* to the "generous" case above. The budget floor pushed the search toward a larger act-set, and it found a real, different, better threshold (0.333 instead of the natural search's 0.467) that satisfies alpha=0.3 *and* a 50% budget simultaneously. This is exactly the kind of case worth reporting honestly rather than silently dropping: my alpha/budget choice, informed by the *unconstrained* natural rate alone, wasn't a reliable predictor of whether the *budget-constrained* search would find a passing candidate -- the search space has more structure than a single "natural rate" number captures. |
| `gemma3:4b` | both (budget=0.5 and 0.25) | **Uncertifiable regardless of budget, correctly not blamed on the budget.** `achieved=False`, `conflict=False`, `alpha_only_achieved=False` in both cases -- alpha=0.25 itself is uncertifiable on this model's hard-benchmark data with or without a budget, and the guarantee text says so (the ordinary "no threshold could certify alpha" message), not the budget-conflict message. This is the intended contrast case: a real demonstration that DeferGuard doesn't mislabel "alpha itself is uncertifiable" as a budget conflict. |

**Takeaway:** 2 of 4 models produced a genuine, real conflict at the tight budget
exactly as predicted; 1 model's predicted conflict didn't materialize (a real, useful
finding about the limits of predicting budget outcomes from the unconstrained rate
alone, not a bug); 1 model correctly demonstrated the "uncertifiable regardless"
non-conflict case. All four `conflict`/`alpha_only_achieved` flags and guarantee texts
behaved exactly as designed -- no case silently favored alpha over the budget or vice
versa.

## SegregativityRouter: an illustrative real-model exercise, not a validation of routing quality

### Why this is scoped down, stated upfront

Two real, distinct limitations made a full-benchmark real-model validation infeasible,
identified before running anything (see the approved methodology):

1. **Segregativity needs actual predicted-answer text, not just correct/incorrect.**
   Nothing persisted from the Phase 1/2 validation or this round's `GroupCalibrator`
   fetch stores a model's actual response string -- only `correct_strict`/`correct_naive`
   booleans. Some fresh, targeted capture was unavoidable to exercise the real mechanism
   with real answers at all.
2. **Most of the benchmark has no realistic answer overlap across different questions.**
   Arithmetic answers are effectively unique numbers; general-knowledge answers are
   unique strings. Restricting `Y_check_k` to "prediction and truth both in this
   question's candidate set" would land on an empty restricted set almost everywhere
   outside one category, making segregativity's 0.0-by-convention default fire
   constantly and say nothing informative.

**Capitals is the one category where this isn't true**: every answer is drawn from the
same closed, real vocabulary of national capitals, so a wrong answer to one capital
question can be -- and plausibly is -- the correct answer to a *different* capital
question in the same set. That's genuine, meaningful overlap to restrict on, and the
only category in this benchmark where segregativity has a real chance to be
informative.

**Two caveats stated as plainly as the methodology itself, not buried:**

- **This is illustrative, not a validation of the paper's routing-quality claim.**
  Checkpoint 1 already established there is no proven guarantee on segregativity-based
  routing to validate -- the source paper evaluates it only empirically. This exercise
  runs the real mechanism against real model behavior; it does not, and cannot, prove
  the paper's claim.
- **The same 4 models play two roles here that a real deployment would keep separate.**
  These 4 models both (a) generate the candidate-set ambiguity (their disagreement *is*
  what makes `candidate_set` non-trivial) and (b) are the experts being routed between.
  A real production use of `SegregativityRouter` would have `Gamma_alpha(x)` come from
  one classifier's own conformal wrapper, entirely independent of the expert pool being
  routed to -- this exercise conflates the two roles for practical reasons (it's the
  only way to get a real candidate set without DeferGuard building one itself), not
  because that's how the component is meant to be used. Nobody should read this section
  as "here's how to deploy SegregativityRouter" -- it's "here's the real mechanism
  running on real model output, with the scope limitations named."

### Methodology

- Pooled 40 easy-benchmark + 40 hard-benchmark capitals questions = 80 real capital
  questions, all with a single, undisputed answer.
- Fresh capture (not reused): for each of the 4 models, K=5 completions per question
  (matching the easy benchmark's original K), recording the actual majority-vote
  **answer text** via the same self-consistency procedure as
  `test_ollama_qa.py`/`test_ollama_qa_hard.py` -- 1,600 new API calls total.
- **Canonicalization, a necessary methodology step for free text, not multiple-choice:**
  segregativity's accuracy computation needs discrete, exactly-comparable labels
  (`prediction == truth`), but models produce free text. Each model's raw answer is
  normalized (diacritics stripped via Unicode NFKD, curly quotes -> straight, truncated
  at the first newline -- see below for why this normalization step exists and what it
  fixed) and then mapped to whichever of the 80 known capital strings it contains as a
  word-boundary match (the same word-boundary logic as `test_ollama_qa_hard.py`'s
  `_contains_answer`); if none match, the normalized text stands as its own distinct
  (near-certainly wrong) label. This canonicalizes "correct but verbose/accented/
  differently-punctuated" answers to the ground-truth spelling while preserving
  genuinely different wrong answers as distinct labels.
- Per question, `candidate_set` = the deduplicated set of the 4 models' canonical
  answers to *that specific question*. Most collapse to a singleton (models agree);
  the informative cases are where they don't.
- For each question with a genuinely ambiguous candidate set, build each model's
  `ExpertAssessment` via **leave-one-out** (its own 79-question history, excluding the
  question being routed) so no expert is scored on the case it's being evaluated
  against, then route via `SegregativityRouter` (`scoring_family="lac"`,
  `tie_break="most_accurate_overall"`). Reported per question: the candidate set, every
  expert's segregativity score, which expert was chosen, and whether that expert's real
  (held-out) answer to the question was actually correct.

### A real methodology bug caught mid-exercise, fixed, and both results reported

The first pass flagged **7/80** questions as "genuinely ambiguous" (candidate set size
> 1). Before trusting that number, I checked the actual raw text behind each one (this
project's standing practice: verify mechanisms, don't trust a summary statistic in
isolation) -- and 3 of the 7 turned out to be **text-normalization artifacts, not real
disagreement**: all 4 models actually gave the *same* correct answer, just with
diacritics (`brasília` vs. the benchmark's ASCII `brasilia`), a curly vs. straight
apostrophe (`n'djamena` vs. `n'djamena`), or a rambling continuation after the correct
answer (`phi4:14b`: `"yaoundé\n\n(note: the dual capitals are yaoundé and douala;
however, ya"`) that a naive ASCII-only word-boundary match didn't see through. The
canonicalization step was fixed (strip diacritics via Unicode NFKD, normalize curly
quotes, truncate at the first newline) -- zero new API calls, same captured data,
better processing -- and re-run. Result: **4/80** questions are genuinely ambiguous
after the fix: Palau, Djibouti, San Marino, and Rwanda. Both numbers are reported here
rather than only the corrected one, since the correction itself (and why 3 of 7 weren't
real disagreement) is part of the honest finding.

### Results

**Segregativity itself was uninformative in all 4 genuinely-ambiguous cases** -- every
expert's restricted accuracy tied, so every routing decision was actually made by the
`tie_break="most_accurate_overall"` rule, not by segregativity's own discriminating
mechanism:

| Question | True answer | Candidate set | Segregativity scores | Restricted set sizes | Routed to | That model's actual answer | Correct? |
|---|---|---|---|---|---|---|---|
| Capital of Palau? | ngerulmud | {koror, ngerulmud} | all 0.0 | all 0 | `phi4:14b` | ngerulmud | **yes** |
| Capital of Djibouti? | djibouti | {djibouti, jibuti} | all 0.0 | all 0 | `llama3.2:3b` | jibuti | **no** |
| Capital of San Marino? | san marino | {podgora, san marino} | all 0.0 | all 0 | `phi4:14b` | san marino | **yes** |
| Capital of Rwanda? | kigali | {nairobi, kigali} | all 1.0 | all 1 | `phi4:14b` | kigali | **yes** |

Spot-check: 3/4 routed choices were actually correct.

**Why segregativity itself never discriminated, verified concretely:** with only 80
capitals questions and 4 experts whose overall accuracy is high and close together
(77-80 correct out of 80 after the fix), the leave-one-out restricted set
(`Y_check_k`) for these specific 2-answer candidate sets was empty for every expert on
3 of the 4 questions (no expert's own history happened to contain *both* a prediction
and a truth from that exact 2-answer set), and size-1-and-unanimous on the 4th
(Rwanda). Segregativity's own 0.0-by-convention default (or a trivial size-1 tie)
fired every time, so the tie-break rule did 100% of the real routing work in this
exercise -- not a flaw in the implementation, but a real limitation of applying
segregativity to a small, high-accuracy expert pool and a small candidate-set space:
there simply wasn't enough restricted data for the mechanism to have anything to say.

**Why Djibouti routed to `llama3.2:3b` specifically, verified rather than left as an
odd-looking result:** `llama3.2:3b` has exactly one wrong answer among all 80 capitals
questions -- Djibouti itself (it answered "jibuti", an alternate transliteration that
doesn't match the benchmark's canonical spelling). Leave-one-out excludes the question
being routed from each expert's own history, so removing Djibouti from `llama3.2:3b`'s
history leaves it with a perfect 79/79 -- exactly tying `phi4:14b`'s LOO accuracy
(80/80 overall, so any single exclusion still leaves 79/79). The `most_accurate_overall`
tie-break's own secondary tie-break (alphabetical) then picked `llama3.2:3b` over
`phi4:14b` ("llama3.2:3b" < "phi4:14b"). Confirmed directly against the raw per-model
data, not inferred -- a fully traceable mechanism, and incidentally the one case where
the routing choice was wrong (matching the actual result above).

### Honest takeaway

This exercise ran the real segregativity mechanism and routing rule against real model
disagreement, with a genuine, fixed methodology bug caught and corrected along the
way -- but it turned out **less informative than hoped**: at this scale (80 questions,
4 high-accuracy experts), segregativity's restriction step almost never had enough data
to differentiate experts, so the tie-break rule -- not segregativity itself -- drove
every real routing decision observed. This is a real, useful finding about the
mechanism's data requirements, not a validation failure to hide: a larger pool of
lower-accuracy, more genuinely differentiated experts, or a candidate-set domain with
more overlap per question, would be needed to see segregativity's own restriction step
actually discriminate. Combined with the two caveats already stated up front (no proven
routing-quality guarantee to validate; the same models playing both the
candidate-set-generating and expert roles here, which a real deployment would keep
separate), this section should be read as "the real mechanism, real limitations and
all" -- not as evidence the component works well in practice, which would need a
larger, more realistic exercise to show either way.

## Summary

| Feature | Real-model finding |
|---|---|
| `GroupCalibrator` | Clean, dramatic, and consistent across all 4 models: group-blind calibration always "achieved" a threshold that, in reality, was wrong 53-100% of the time specifically on arithmetic questions; `GroupCalibrator` never reproduced that false certification, always honestly declining to certify arithmetic instead. |
| Cost-aware calibration | 2 genuine real conflicts, 1 real "uncertifiable regardless" contrast case, and 1 predicted conflict that didn't materialize (itself an honest, informative finding) -- every `conflict`/`alpha_only_achieved` flag and guarantee message behaved exactly as designed across all 4 real cases. |
| `SegregativityRouter` | Real mechanism, real limitations: a genuine text-normalization bug was caught and fixed mid-exercise (7/80 -> 4/80 genuinely ambiguous questions), and the corrected result showed segregativity itself never had enough restricted data to discriminate between 4 high-accuracy experts at this scale -- the tie-break rule, not segregativity, drove every observed routing decision. Reported as a real limitation, not smoothed over. |
