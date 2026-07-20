# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.3.0] - 2026-07-20

### Added — Phase 3 (multi-expert routing + conditional coverage)
- `routing.SegregativityRouter` -- training-free routing of an already-escalated
  case to a specific expert among several, implementing the segregativity
  criterion (Eq. 2/3 and the routing rule, including the LAC-vs-APS/RAPS
  empty-candidate-set branch) from Bary, Macq & Petit, *"No Need for Learning
  to Defer? A Training-Free Deferral Framework to Multiple Experts through
  Conformal Prediction"* (arXiv:2509.12573, preprint -- not yet peer-reviewed,
  cited as such). Zero code coupling with `core.calibrator.Calibrator` --
  composes as a separate, optional second-stage decision (see
  `docs/multi_expert_and_conditional_coverage.md`). `add_expert`/`remove_expert`
  give a concrete, tested form of the paper's "no retraining" claim.
- `core.GroupCalibrator` -- an error-rate guarantee that holds *within*
  caller-declared subgroups (`CalibrationExample.metadata`, reserved for
  exactly this in Phase 1), not just marginally overall. Implements Vovk's
  conditional ICP / Mondrian conformal prediction mechanism (*"Conditional
  Validity of Inductive Conformal Predictors,"* ACML 2012 / PMLR 25:475-490,
  arXiv:1209.2673): partition by a metadata key, calibrate independently
  within each partition using the *same*, unmodified `Calibrator` -- this
  needed no new statistical derivation (see `core/group_calibrator.py`'s
  module docstring for why). Deliberately does not promise coverage over
  arbitrary after-the-fact subgroups, only the fixed partition declared at
  fit time, per the impossibility result in Barber, Candès, Ramdas &
  Tibshirani, *"The Limits of Distribution-Free Conditional Predictive
  Inference"* (arXiv:1903.04684) -- `decide()` raises `UnknownGroupError` for
  an undeclared group by default (`unseen_group_policy="pool_all"` is an
  explicit, documented opt-in to a weaker marginal fallback). Splitting one
  calibration set across K groups multiplies the total data requirement by
  roughly K, since each group pays the same `derive_minimum_n` floor a
  whole-population `Calibrator` would; see the new doc for concrete numbers.
  **Deferred, not silently dropped**: Ding, Angelopoulos, Bates, Jordan &
  Tibshirani's clustering approach for many-small-groups (*"Class-Conditional
  Conformal Prediction with Many Classes,"* NeurIPS 2023, arXiv:2306.09335)
  is a real, citable mitigation this phase does not implement -- noted as
  future work in `docs/multi_expert_and_conditional_coverage.md`.
- Cost-aware calibration -- `Calibrator(alpha=..., max_escalation_rate=...)`
  respects both the error-rate target and a budget on how often a human gets
  paged. Purely additive: `max_escalation_rate` defaults to `None`, which
  preserves every pre-Phase-3 `Calibrator`/`RiskControlMethod` call site's
  behavior exactly. Mechanism needed no new search algorithm -- an escalation
  budget translates directly to an extra floor on the existing `min_n_act`
  parameter. **The conflict case is explicit, not silently resolved**: when
  alpha is achievable alone but not simultaneously with the budget,
  `ThresholdResult.conflict=True` and DeferGuard fails closed (escalates
  everything) exactly like the ordinary "alpha uncertifiable" case, while the
  guarantee text names the conflict and states what escalation rate alpha
  alone would have needed. A cost-aware `fit()` call costs roughly double an
  ordinary one (the search runs twice) -- documented in `core/risk_control.py`.
- Tests: independent hand-computed oracles throughout (segregativity scores
  verified by hand against Eq. 2/3, cost-aware conflict/no-conflict cases
  verified via independent `scipy.stats.beta.ppf` derivations, matching this
  project's existing testing discipline -- see the Phase 1 "Fixed" entry
  below). Explicit tied-value edge case tests (segregativity score ties
  across tie-break modes; a coarse/discrete signal within one
  `GroupCalibrator` group) given this project's history with the
  `check_monotonicity` tied-value bug. New negative control
  (`tests/coverage_validation/synthetic/test_negative_controls.py::TestGroupBlindCalibrationViolatesPerGroupCoverage`):
  deliberately calibrates group-blind and confirms a real, measurable
  per-subgroup coverage violation (true risk >2x alpha on a "hard"
  subpopulation, despite the marginal fit reporting `achieved=True`), then
  confirms `GroupCalibrator` on the identical data does not exhibit it.
- Docs: `docs/multi_expert_and_conditional_coverage.md` (Phase 3 API
  reference). README Roadmap updated.

### Added — Phase 3 real-world validation
- `docs/phase3_real_world_validation.md` -- real-model validation of all three Phase 3
  features against 4 of the 5 previously-validated Ollama models (`hermes3:8b` dropped;
  its profile duplicated `llama3.2:3b`'s). `qwen2.5:7b`/`gemma3:4b` reuse already-persisted
  hard-benchmark (K=15) data with zero fresh API calls (noted explicitly that this data
  is from the prior *targeted re-run*, a different stochastic draw than the original
  published table -- confirmed `select_threshold` is byte-identical pre/post the Phase 3
  refactor on this data); `llama3.2:3b`/`phi4:14b` needed a fresh K=15 run.
- `GroupCalibrator`: split each model's 160-example hard-benchmark set into 2 groups
  (`arithmetic` n=70, `knowledge` n=90 -- the 4 raw categories are individually too small
  to clear `derive_minimum_n` at any meaningful alpha). Real result, consistent across
  all 4 models: group-blind (marginal) calibration always reports `achieved=True` while
  the arithmetic subgroup's real empirical risk is 0.53-1.00 (always far above alpha);
  `GroupCalibrator` never reproduces this, always honestly declining to certify
  arithmetic instead.
- Cost-aware calibration: reused the same data (zero additional API calls). 2 genuine
  conflicts materialized as predicted (`qwen2.5:7b`, `llama3.2:3b`); 1 predicted conflict
  (`phi4:14b`) did not materialize -- reported honestly, with the mechanism (the budget
  floor pushed the search to a different, better threshold) explained, not hidden; 1
  "uncertifiable regardless of budget" contrast case confirmed (`gemma3:4b`).
- `SegregativityRouter`: illustrative exercise (not a routing-quality validation --
  none exists to validate) scoped to the one benchmark category with real answer-space
  overlap (capitals). Caught and fixed a real methodology bug mid-exercise (naive
  ASCII-only canonicalization flagged 7/80 questions as "ambiguous"; 3 were
  diacritic/punctuation/rambling-continuation artifacts of the same correct answer, not
  real disagreement -- fixed with zero new API calls, corrected to 4/80). Honest
  finding: in all 4 genuinely-ambiguous cases, segregativity's own restriction step
  never had enough leave-one-out data to discriminate between 4 high-accuracy experts,
  so the tie-break rule drove every real routing decision -- reported as a real
  limitation of the mechanism at this scale, not smoothed over. Explicitly names that
  the same 4 models play both the candidate-set-generating and expert roles here, which
  a real deployment would keep separate.
- README documentation list and this changelog updated accordingly.

## [0.2.0] - 2026-07-20

### Fixed — core.validation.check_monotonicity false-positive local reversal on tied signal values
- `check_monotonicity` could flag a false-positive "significant local
  reversal" when a bin boundary split a group of tied signal values --
  discovered via real-model validation against `qwen2.5:7b` and
  `gemma3:4b` (see docs/real_world_validation.md's "Harder-benchmark
  validation" section). With a coarse or discrete signal (e.g. low-`K`
  self-consistency), many examples can legitimately share one signal
  value; the previous strict equal-frequency binning didn't account for
  this and could split that tied block across a bin boundary, producing
  two bins with the *same* signal value but different real error rates --
  which the pairwise reversal test then flagged as a reversal despite
  there being no actual ordinal signal difference for any threshold to
  act on. Recomputing both affected models' actual persisted run data
  through the fixed function: both flip from `is_monotonic=False` to
  `is_monotonic=True` (`significant_inversions` 1 -> 0 for both) -- the
  original "not monotonic" verdict for these two models was the bug, not
  a real property of their signals.
- Fix: `_tie_safe_bin_indices` (`core/validation.py`) re-bins around tied
  signal values so a bin boundary never splits a run of identical signal
  values -- merging what would have been multiple bins into one where
  necessary, rather than the previous strict equal-frequency split.
  Behavior for continuous, tie-free signals (the common case, e.g.
  logprob-derived confidence) is unchanged. Design reasoning (including
  why re-binning was chosen over excluding tied-boundary pairs from the
  reversal test) documented in the function's docstring.
- Tests: `tests/unit/test_validation.py::TestCheckMonotonicity` gained a
  by-construction regression test reproducing the exact discovered
  mechanism (confirmed to falsely trip the old naive binning at
  Fisher-exact p=0.013, confirmed fixed) and a paired positive control
  proving the fix doesn't suppress genuine local reversals, only
  tied-value false positives. Confirmed the existing negative-control
  suite (`tests/coverage_validation/synthetic/test_negative_controls.py::TestBrokenMonotonicity`,
  which uses a continuous, tie-free synthetic reversal) is unaffected.

### Added — Phase 2 (pluggable signal adapters + ConformGuard interoperability)
- `signals.LogprobSignal` -- length-normalized sequence probability
  (`exp(mean(logprobs))`) from token or total log-probabilities.
- `signals.JudgeScoreSignal` -- validated passthrough / linear rescale of
  an arbitrary LLM-judge (or other heuristic) score; deliberately no
  algorithm, per `docs/choosing_a_confidence_signal.md`.
- `signals.EnsembleVoteSignal` -- linear opinion pool aggregation of
  multiple agents' verbalized probabilities, implementing Definition 1
  (Sec 3.3) of Wang et al., "From Debate to Decision: Conformal Social
  Choice for Safe Multi-Agent Deliberation" (arXiv:2604.07667), with the
  paper's own uniform-weighting default. See `signals/ensemble.py` for the
  cited equation and what's deliberately out of scope (the source paper's
  downstream conformal-prediction-set machinery, which operates over a
  space of candidate answers rather than DeferGuard's single-float,
  single-threshold model).
- `integrations.conformguard_adapter` -- converts a real ConformGuard
  `WrapResult` / `WrapCallResult` / `MultiCheckWrapResult` decision into a
  DeferGuard signal. Built by reading the actual public `conformguard`
  package's source and round-tripping real `wrap()` calls against it, not
  assumed -- this project's own earlier build notes anticipated a
  `ToolCallGuard` class that does not exist in the real package; see the
  module docstring for the specific discrepancies found (including that
  `WrapCallResult`, the type actually returned by calling a wrapped
  function, is not a subclass of `WrapResult`, which is why this adapter
  dispatches on attribute presence rather than `isinstance`). Duck-typed
  and import-free at runtime: installing plain `deferguard` still pulls in
  no ML-stack and no `conformguard` dependency.
- `telemetry.drift` -- `check_drift` / `check_drift_from_audit_log` compare
  the live "act" error rate (once delayed ground truth is available)
  against the calibrated `alpha` target via a one-sided binomial test, and
  warn (`DriftWarning`) on significant drift. Monitoring only -- never
  calls `Calibrator.recalibrate()`. Reads from `persistence/audit_log.py`
  (built in Phase 1 for this); since that log format has no unique
  per-decision ID, ground-truth correlation is documented as the caller's
  responsibility rather than silently assumed away.
- `deferguard[conformguard]` extra installs the real `conformguard`
  package. `deferguard[signals]` is intentionally empty -- **a final,
  deliberate decision, not a placeholder** (see the comment directly above
  `signals = []` in `pyproject.toml`, which says so explicitly for anyone
  tempted to "fix" it later): the signal adapters above are pure
  computation over values the caller already has, none of them call a
  model API, so none need `anthropic`/`openai`, and adding those SDKs here
  would force a heavy, functionally-unused install on every
  `deferguard[signals]` user. The extra name itself is kept (not removed)
  as a reserved slot for a genuinely different, not-yet-built future
  feature -- signal-*extraction* helpers that call a model directly to
  produce a signal -- whose dependencies belong here if and when that
  feature is actually built.
- Docs: `docs/signals_and_integrations.md` (Phase 2 API reference).
  `docs/choosing_a_confidence_signal.md` updated to point at it instead of
  its earlier "lands in Phase 2" placeholders.
- Tests: independently-derived oracles throughout (hand-computed literals
  for the simple closed-form signal transforms; a genuinely different
  library call, `numpy.average`, cross-checking `EnsembleVoteSignal`;
  direct combinatorial binomial-tail summation cross-checking
  `check_drift`'s p-value against `scipy.stats.binomtest`), each explicitly
  reasoned about per this project's own testing discipline (see the Phase 1
  "Fixed" entry below) rather than assumed sufficient.

### Fixed — Phase 2 pre-merge review
- `tests/unit/test_integrations_conformguard_adapter.py`: removed a
  vacuous assertion (`assert "conformguard" not in sys.modules or True`,
  which is `True` regardless of the left operand and therefore checked
  nothing) that had been left in front of the real check in
  `TestNoRuntimeConformguardDependency`; the source-inspection loop
  immediately after it was already doing the actual work and needed no
  assertion before it.
- Closed a gap flagged in the Phase 2 acceptance checklist:
  `test_from_multi_check_result_against_real_class` (and, it turned out,
  `test_from_wrap_result_against_real_class`, which had the same gap even
  though the original checklist described it as already round-tripped)
  constructed a `WrapResult`/`MultiCheckWrapResult` directly via its
  pydantic constructor instead of actually calling conformguard's
  `calibrate()`/`wrap()` and `calibrate_multi_check()`/`decide_multi_check()`.
  Both now round-trip through the real API (150 calibration examples each,
  comfortably above conformguard's own `hard_minimum_size=100`), confirmed
  to still skip cleanly without `conformguard` installed and to pass when
  it is.

### Added — real-model validation
- `tests/coverage_validation/live/test_ollama_qa.py` -- opt-in (`@pytest.mark.live`)
  self-consistency validation against real, locally-running open-weight
  models via Ollama's HTTP API (stdlib `urllib.request`, no extra
  dependency), mirroring the existing Anthropic-tier live test's pattern
  and question format. Skips cleanly if Ollama isn't reachable or a model
  isn't pulled.
- `docs/real_world_validation.md` -- real results (not projected) from
  running that test against 5 models (`qwen2.5:7b`, `llama3.2:3b`,
  `hermes3:8b`, `gemma3:4b`, `phi4:14b`): 4 of 5 produced a monotonic
  self-consistency signal and cleanly calibrated; `phi4:14b` did not
  (Spearman rho=-0.007, p=0.93 -- reported honestly, not hidden).
- `tests/coverage_validation/live/test_ollama_qa_hard.py` -- a second,
  harder-difficulty companion benchmark (K=15, 160 harder-but-still-
  objectively-verifiable questions) built after the easy benchmark's own
  limitation showed up: every model's calibration sweep certified
  n_act=160/160 at every alpha, so the sweep never actually demonstrated a
  real act/escalate split. Also adds a word-boundary correctness check
  (vs. the easy benchmark's raw substring match), motivated by observing
  `phi4:14b` ramble into unrelated text after its answer during a pre-run
  spot-check; the run itself measured 0/160 naive-vs-strict disagreements
  for every model, reported honestly either way.
- `docs/real_world_validation.md` -- new "Harder-benchmark validation"
  section with real per-model results and an easy-vs-hard comparison.
  Mixed, non-uniform outcome, reported as such: `llama3.2:3b` and
  `hermes3:8b` both produced a real threshold-dependent act/escalate
  split while staying monotonic; `qwen2.5:7b` got a real split at looser
  alphas but lost monotonicity and failed to certify at alpha=0.2;
  `gemma3:4b` regressed -- lost monotonicity and failed to certify at
  *any* swept alpha; `phi4:14b` reversed from not-monotonic on the easy
  benchmark to monotonic on the hard one, producing the largest real split
  observed in the whole exercise.

### Added — Phase 1 (core calibration engine + single-signal decisions)
- `Calibrator` implementing a Bonferroni-corrected, simultaneous
  Clopper-Pearson threshold selection over the selective (act-vs-escalate)
  risk, with `.fit()`, `.decide()`, `.recalibrate()`, `.save()`, `.load()`.
  Delivers a training-conditional (high-probability-over-the-calibration-draw)
  guarantee, a deliberate departure from vanilla marginal CRC -- see
  `docs/architecture.md` for why a naive selective-risk port of the
  published CRC formula was tried first, found to under-cover via
  property-based Monte Carlo testing, and replaced.
- `RiskControlMethod` interface with a `ConformalRiskControl` implementation.
- Assumption checks: minimum calibration-set-size guard (re-derived for the
  Bonferroni-Clopper-Pearson method), monotonicity check (Spearman
  correlation + a Fisher-exact-test-based local-reversal check),
  distribution-shift proxy for the exchangeability assumption.
- Local JSON persistence for calibration state and an append-only audit log.
- CLI: `deferguard calibrate`, `deferguard check`, `deferguard audit`,
  `deferguard recommend-alpha`.
- Coverage-validation suite (synthetic known-distribution + negative
  controls) and hypothesis-based property tests.
- Examples: support-bot escalation, moderation pipeline, multi-agent
  ensemble.
- Docs: architecture, understanding-the-guarantee, choosing-a-signal.

### Fixed
- `core/risk_control.py`: `ConformalRiskControl.select_threshold` returned
  on the first search-grid candidate whose bound cleared `alpha` instead of
  scanning the full grid for the largest-act-set passing candidate, as
  documented. Always safe (every grid point is individually valid under the
  union bound), but needlessly conservative -- mean escalation rate at
  `alpha=0.05` dropped from 92.3% to 43.0% on the coverage suite's
  well-separated benchmark once fixed. See `docs/architecture.md`.
- Test suite: audited every test in `tests/unit`, `tests/property`,
  `tests/coverage_validation/synthetic`, `tests/integration`, and
  `tests/coverage_validation/live` for assertions that re-derive an
  "expected" value by mirroring the algorithmic strategy of the code under
  test rather than an independent source -- the exact pattern that let the
  `select_threshold` bug above hide inside its own property test. Found and
  fixed three instances (all in `tests/unit/test_risk_control.py`,
  `tests/unit/test_validation.py`, and `tests/property/test_coverage_property.py`;
  none had actually let a bug through, but all were structurally capable of
  it -- demonstrated concretely for the `recommend_alpha` case by injecting
  a broken implementation and confirming the old test still passed).
  `tests/integration/test_cli.py` and
  `tests/coverage_validation/live/test_real_model_qa.py` audited clean. See
  `docs/architecture.md`.
