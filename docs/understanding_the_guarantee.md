# Understanding the guarantee

Read this before you wire a DeferGuard decision into anything that acts on its own.
The biggest risk this project poses isn't a bug — it's someone treating the guarantee
as unconditional when it isn't.

## What the guarantee actually says

When `Calibrator.decide()` returns `action="act"`, the attached `guarantee` string
says something like:

> With probability at least 95.0% over this calibration draw, at most 5.0% of ACT
> decisions are wrong, assuming the calibration set and live traffic are
> exchangeable... Calibrated with Conformal Risk Control on n=940 examples on
> 2026-07-19.

Every clause in that sentence is load-bearing. Let's take them apart.

### "At most 5.0% of ACT decisions are wrong"

This is about the **selective** error rate — the fraction of cases where DeferGuard
said "act" that were actually wrong. It says nothing about cases where DeferGuard
said "escalate": those are handled by a human, and their error rate (whatever it is)
isn't part of this number. If your escalation rate is high, this guarantee is
compatible with a system that's *mostly* asking a human — that's by design; DeferGuard
optimizes for a bounded error rate on the autonomous slice, not for how big that
slice is (a budget on escalation *rate* is future work — see the project's roadmap).

### "With probability at least 95.0% over this calibration draw"

This is the part that's easy to misread. It does **not** mean "95% of individual ACT
decisions are correct" (that's the 5% figure above) and it does **not** mean "if you
ran this calibration 100 times, the average error rate across all 100 runs would be
5%" (that would be a weaker, *marginal* guarantee).

It means: if you calibrated on a fresh batch of `n=940` examples over and over, in
about 95% of those calibration runs, the resulting threshold's *true* error rate would
be at most 5%. **You calibrated once.** You don't get to know, after the fact, whether
your particular calibration landed in the lucky 95% or the unlucky 5% — but the
procedure was built so that, over the randomness of drawing your specific calibration
set, the odds were 95-to-5 in your favor. This is what's called a *training-conditional*
guarantee (as opposed to CRC's original *marginal* guarantee, which only bounds an
average over hypothetical re-calibrations, not any single one).

DeferGuard deliberately targets the training-conditional guarantee — see
`docs/architecture.md` for why — because it's a better match for what you probably
want to hear before trusting *this specific* calibration, not an abstract long-run
average. The cost is that it needs more calibration data than a marginal guarantee
would for the same `alpha` (see `core.validation.derive_minimum_n`).

### "Assuming the calibration set and live traffic are exchangeable"

This is the assumption everything else depends on, and it's the one DeferGuard
**cannot check for you**.

"Exchangeable" means: a live case, statistically, looks like it could have been drawn
at random from the same population your calibration set came from. If that's true,
the math holds. If it's not — if the live population has shifted from what you
calibrated on — the guarantee can silently stop holding, and DeferGuard has no way to
detect this from the calibration set alone (by definition: the calibration set doesn't
know what happens after it was collected).

Concretely, exchangeability breaks when:

- **The underlying model changes** — a new model version, a new prompt, a fine-tune.
  Its confidence signal may no longer mean what it meant when you calibrated.
- **The user population shifts** — a new customer segment, a new market, a new
  product surface routing different kinds of cases into the same pipeline.
- **The task distribution drifts** — seasonal effects, new categories of requests,
  adversarial inputs designed to look confident.
- **Time simply passes** — even without any deliberate change, real-world
  distributions drift; a calibration from six months ago is a weaker bet than one from
  last week.

None of these will raise an exception. Your code will keep running, `decide()` will
keep returning `act`/`escalate`, and the guarantee string will keep printing the same
confident-sounding sentence — because the sentence is *conditionally* true, and
DeferGuard has no way to know the condition stopped holding.

**What to do about it:**

1. **Recalibrate on a schedule**, not just when something visibly breaks. `alpha` is a
   target error rate, not a fire alarm.
2. **Recalibrate immediately after any change** to the model, judge, prompt, or expert
   pool that produces your signal.
3. Use `core.validation.check_distribution_shift` when you have two batches to
   compare (e.g. your original calibration set and a fresh recalibration batch, or a
   recent live sample) — it's a best-effort proxy (a Kolmogorov-Smirnov test on the
   signal marginal) that can catch *some* shifts, but not all: it only sees the
   distribution of the signal itself, not the relationship between the signal and
   correctness. A shift that changes what a given signal value *means* without
   changing how often that value appears (exactly the scenario in this project's
   `tests/coverage_validation/synthetic/test_negative_controls.py` exchangeability
   negative control) will not be caught by this proxy. Absence of a detected shift is
   not proof of exchangeability — it's the absence of the one specific kind of
   evidence this check is capable of producing.
4. Once ground truth becomes available for live decisions (e.g. delayed human
   feedback), track the live "act" error rate and compare it to `alpha` — this is
   exactly what Phase 2's drift monitoring is for, and why `persistence/audit_log.py`
   exists starting in Phase 1, even before anything consumes it.

## What happens when monotonicity is violated

The second assumption, checked automatically (unlike exchangeability), is that higher
signal genuinely correlates with a higher correctness rate. If it doesn't —
`core.validation.check_monotonicity` fires a `MonotonicityWarning` — the threshold
search still runs and still returns a number, but that number is arithmetically
well-defined and **statistically meaningless**. `tests/coverage_validation/synthetic/
test_negative_controls.py::TestBrokenMonotonicity` demonstrates this concretely: with
a deliberately reversed signal, the certified threshold's true error rate exceeds the
target `alpha`, even though the arithmetic "succeeded." Never suppress or ignore this
warning without investigating why it fired.

## What happens when nothing can be certified

If `Calibrator.fit()` cannot find any threshold satisfying `alpha` from the available
data, `achieved` is `False`, `decide()` always returns `"escalate"`, and the guarantee
string says so explicitly ("No threshold in this calibration set could certify...").
This is the honest outcome for insufficient signal quality or insufficient headroom
above the minimum-n floor — not a bug, and not silently downgraded to a weaker,
uncertified number.

## In one sentence

DeferGuard turns a threshold you'd otherwise pick by feel into one with a provable
property — but the property is conditional on your calibration data still describing
your live traffic, and that condition is yours to maintain, not something the library
can verify for you.
