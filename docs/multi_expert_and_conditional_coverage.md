# Multi-expert routing and conditional coverage (Phase 3)

This document covers Phase 3's three additions: routing to a specific expert among
several (not just binary act/escalate), an error-rate guarantee that holds *within*
caller-declared subgroups (not just marginally overall), and calibration that respects
both an error-rate target and a budget on how often a human gets paged. All three are
purely additive — nothing here changes `Calibrator`'s existing behavior when you don't
opt in (see each section for exactly what stayed backward-compatible).

## `routing.segregativity.SegregativityRouter`

Routes an *already-escalated* case to whichever expert (of several) has the best track
record on the specific ambiguity in play, without retraining anything. Implements the
segregativity criterion from Bary, Macq & Petit, *"No Need for Learning to Defer? A
Training-Free Deferral Framework to Multiple Experts through Conformal Prediction"*
(arXiv:2509.12573, preprint):

```
Y_check_k := {(y_hat_k, y) in Y_k : y_hat_k in Gamma_alpha(x) and y in Gamma_alpha(x)}
segregativity_k(Gamma_alpha(x)) := mean(1[y_hat_k == y] over Y_check_k)
```

i.e. an expert's accuracy restricted to the sub-region of the label space the model is
currently unsure about (`Gamma_alpha(x)`, a conformal prediction set), not their overall
accuracy. See `routing/segregativity.py`'s module docstring for the full mechanism,
including the routing rule (singleton set → act autonomously; ambiguous set → route to
`argmax_k` segregativity; empty set → a scoring-family-dependent branch, LAC vs.
APS/RAPS) and — importantly — what this module deliberately does *not* implement: it
does not build `Gamma_alpha(x)` itself (that's the caller's classifier's job, same
boundary as `signals/` not calling a model API), and there is no proven bound on the
routing decision's own reliability, only the source paper's empirical validation.

```python
from deferguard.routing import SegregativityRouter, ExpertAssessment

router = SegregativityRouter(
    experts={
        "vet_a": ExpertAssessment(predictions=[...], truths=[...]),
        "vet_b": ExpertAssessment(predictions=[...], truths=[...]),
    },
    scoring_family="lac",             # or "aps_raps"
    tie_break="most_accurate_overall",  # or "random", "cheapest"
)

result = router.route(candidate_set=gamma_alpha_x)
if result.expert is None:
    proceed_autonomously()
else:
    route_to(result.expert)
```

Experts can be added or removed between calls (`router.add_expert(...)`,
`router.remove_expert(...)`) with no retraining and no effect on other experts —
the concrete form of the source paper's "plug-and-play" claim, tested in
`tests/unit/test_routing_segregativity.py`.

**Composing with `Calibrator`**: zero code coupling in either direction. The intended
usage is two separate decisions in sequence — `Calibrator.decide()` still makes the
ordinary binary act/escalate call on whatever scalar signal you have; only when it says
`"escalate"` do you separately consult `SegregativityRouter.route()` (given your own
`Gamma_alpha(x)`) to decide *which* expert.

## `core.group_calibrator.GroupCalibrator`

Guarantees the error rate holds *within* caller-declared subgroups (e.g. per language,
per topic, per risk category) — not just in aggregate. Method: Vovk, *"Conditional
Validity of Inductive Conformal Predictors,"* ACML 2012 / PMLR 25:475-490 (journal
version: *Machine Learning* 92:349-376, 2013; arXiv:1209.2673) — the general,
rigorous form of what "Mondrian conformal prediction" reduces to: partition the
calibration set by a taxonomy (here, a metadata key), and calibrate independently
*within* each partition using the same underlying method.

This needed no new statistical derivation: each group simply gets its own, ordinary,
unmodified `Calibrator`, fit on that group's subset alone. See
`core/group_calibrator.py`'s module docstring for why this is not a simplification —
it *is* Vovk's mechanism, faithfully applied to DeferGuard's existing risk-control
engine.

```python
from deferguard import CalibrationExample
from deferguard.core.group_calibrator import GroupCalibrator, UnknownGroupError

calibration_set = [
    CalibrationExample(signal=0.91, correct=True, metadata={"language": "en"}),
    CalibrationExample(signal=0.44, correct=False, metadata={"language": "fr"}),
    # ...
]

gc = GroupCalibrator(alpha=0.05, group_key="language").fit(calibration_set)
decision = gc.decide(signal=0.83, group="en")

try:
    gc.decide(signal=0.5, group="de")  # never seen at fit() time
except UnknownGroupError:
    ...  # per-group guarantee doesn't cover an undeclared group -- see below
```

### What this does *not* promise

Barber, Candès, Ramdas & Tibshirani, *"The Limits of Distribution-Free Conditional
Predictive Inference,"* Information and Inference 10(2):455-482, 2021 (arXiv:1903.04684)
prove that exact conditional coverage over *arbitrary*, after-the-fact subgroups is
impossible without paying a trivial-bound cost. Their positive result is exactly the
fixed-finite-partition case implemented here: the guarantee holds for the groups you
declare *at calibration time*, not for every possible way of slicing the data
afterward. That's why `decide()` raises `UnknownGroupError` by default for a group
value outside that partition rather than silently reusing another group's threshold —
`unseen_group_policy="pool_all"` is an explicit, documented opt-in to a weaker,
marginal fallback for exactly that case.

### How much data do you need per group

Each group pays the *same* `core.validation.derive_minimum_n` floor a whole-population
`Calibrator` would — there is no group-size discount. At the library's default
alpha=0.05, that's ~940 examples *per group*; alpha=0.1 needs ~390; alpha=0.2 needs
~160. Splitting one calibration set across `K` groups multiplies your total data
requirement by roughly `K` — 5 groups at alpha=0.05 means budgeting for ~4700 total
labeled examples, not ~940. Vovk's own informal guidance (2012) flags a category
smaller than "say, 100" as already too small to trust; Barber et al. (2021) give the
formal version in terms of the achievable group class's VC dimension. Plan calibration
data collection accordingly before deciding how many subgroups to split on.

**Future work, deliberately deferred, not silently out of scope:** if your data doesn't
comfortably support the number of groups you want, this module does nothing about it
automatically. Ding, Angelopoulos, Bates, Jordan & Tibshirani, *"Class-Conditional
Conformal Prediction with Many Classes"* (NeurIPS 2023, arXiv:2306.09335) propose
*clustering* groups with similar behavior before calibrating at the cluster level,
instead of splitting the calibration set every-group-independently — a real, citable
mitigation for many-small-groups that Phase 3 does not implement.

## Cost-aware calibration (`Calibrator(..., max_escalation_rate=...)`)

Respects both an error-rate target (`alpha`) and a budget on how often a human gets
paged (`max_escalation_rate`) — e.g. "at most 5% of ACT decisions are wrong, **and**
escalate at most 20% of the time." Purely additive: `max_escalation_rate` is a new
optional constructor parameter defaulting to `None`, which preserves every existing
`Calibrator` call site's behavior exactly.

```python
calibrator = Calibrator(alpha=0.05, max_escalation_rate=0.2)
calibrator.fit(calibration_set)
decision = calibrator.decide(signal=0.83)
print(decision.escalation_rate)  # achieved escalation rate, if satisfiable
```

Mechanism: an escalation budget of at most `b` is exactly a floor on the act-set size
(`n_act >= ceil((1-b)*n)`) — the same `min_n_act` parameter `core.risk_control` already
used for a different reason, so no new search algorithm was needed.

**The conflict case, on purpose, not silently resolved.** Alpha and the escalation
budget are independent constraints and can conflict — the smallest act-set that
certifies alpha might require escalating more than the budget allows. When this
happens, DeferGuard fails closed (escalates everything), exactly like the ordinary
"alpha uncertifiable" case — it never silently blows through the budget to hit alpha,
and never silently blows through alpha to respect the budget. The decision's
`.guarantee` text names the conflict explicitly and states what escalation rate alpha
alone would have needed, so you can make an informed call (raise alpha, loosen the
budget, or collect more data) instead of seeing an opaque full-escalation fallback. See
`core/risk_control.py`'s module docstring for the full mechanism, including why a
cost-aware `fit()` call costs roughly double an ordinary one (the search runs twice, to
be able to tell the difference between "alpha itself is uncertifiable" and "alpha was
achievable, the budget is what blocked it").

`GroupCalibrator` accepts `max_escalation_rate` too, applied identically to every
group's internal `Calibrator` — group-conditional coverage and cost-aware calibration
compose for free, with no special-casing needed in either module.
