"""Multi-expert routing via segregativity -- training-free, no per-expert
model retraining required.

Source
------
Bary, T., Macq, B., & Petit, L. (2026). *No Need for Learning to Defer?
A Training-Free Deferral Framework to Multiple Experts through Conformal
Prediction*. arXiv:2509.12573 (preprint, v3 -- not yet peer-reviewed at a
venue as of this reading; cited as a preprint, not a refereed result).

Given input ``x``, a model's conformal prediction set ``Gamma_alpha(x)``
(miscoverage level alpha, guaranteeing only the standard marginal
``P(y in Gamma_alpha(x)) >= 1-alpha``), and each expert k's historical
assessment dataset ``Y_k = {(y_hat_k, y)}`` (that expert's own past
predictions vs. ground truth), the paper defines (Eq. 2/3):

    Y_check_k := {(y_hat_k, y) in Y_k : y_hat_k in Gamma_alpha(x) and y in Gamma_alpha(x)}
    segregativity_k(Gamma_alpha(x)) := mean(1[y_hat_k == y] over Y_check_k)

i.e. expert k's empirical accuracy *restricted to the sub-region of the
label space the model is currently unsure about* -- not their overall
accuracy. By convention (this module follows the paper), segregativity is
0.0 when ``Y_check_k`` is empty.

Routing rule (Section 3.1)
--------------------------
1. If ``|Gamma_alpha(x)| == 1``, the model's own prediction is accepted --
   act autonomously, no expert needed.
2. If ``|Gamma_alpha(x)| > 1``, route to ``argmax_k segregativity_k`` --
   whichever expert has the best track record specifically on the labels
   in play right now, not overall. Ties are broken per ``tie_break``
   (the paper mentions both randomly and "the least expensive expert
   among the ones advised, or the most accurate overall" as valid options;
   this module supports all three, see ``SegregativityRouter``).
3. If ``|Gamma_alpha(x)| == 0`` (empty set), behavior is
   scoring-function-dependent and asymmetric, per the paper:
   - **LAC** scores: an empty set typically signals an *ambiguous* input
     near a decision boundary -> fall back to each expert's *unrestricted*
     accuracy over the whole of ``Y_k`` (as if ``Y_check_k := Y_k``), and
     route by argmax of that.
   - **APS/RAPS** scores: an empty set typically signals *extreme model
     confidence* -> accept the model's own prediction without deferral --
     the opposite behavior from the LAC case.
   Which branch fires is controlled by ``scoring_family``; DeferGuard
   cannot infer this from the (caller-supplied) candidate set alone, since
   both branches see the same empty set.

What this module does NOT do (the scope boundary)
-----------------------------------------------------
The paper's ``Gamma_alpha(x)`` is a conformal prediction set built from a
classifier via LAC (Sadinle, Lei & Wasserman 2019, JASA), APS (Romano,
Sesia & Candès 2020, NeurIPS), or RAPS (Angelopoulos et al. 2020,
arXiv:2009.14193) non-conformity scores. DeferGuard does not build
classifiers or conformal prediction sets -- ``core.calibrator.Calibrator``
calibrates a single scalar-signal threshold, not a label-set predictor,
and this module follows the same boundary: ``candidate_set`` (the caller's
already-computed ``Gamma_alpha(x)``) and each expert's ``ExpertAssessment``
(``Y_k``) are caller-supplied inputs, exactly as a confidence signal is
caller-supplied to ``Calibrator.decide()`` (see ``signals/``). This module
implements only the segregativity computation and routing rule (Eq. 2/3
plus the rule above), faithfully, not an approximation of it.

**No proven guarantee on the routing decision itself.** The paper's Eq. 1
guarantee (``P(y in Gamma_alpha(x)) >= 1-alpha``) is about the *prediction
set*, not about segregativity-based routing -- the paper evaluates
routing quality only empirically (CIFAR10-H, HAM10000), with no proven
bound (PAC-type or otherwise) that argmax-segregativity picks a good
expert. Treat ``SegregativityRouter`` as a well-motivated, training-free
heuristic, not a certified decision, unlike ``core.calibrator.Calibrator``'s
CRC-based guarantee.

Composing with ``core.calibrator.Calibrator``
------------------------------------------------
This module has zero code dependency on ``core.calibrator`` (and vice
versa) -- the intended composition is a usage pattern, not a coupling: a
typical pipeline still uses ``Calibrator.decide()`` for the binary
act-vs-escalate call on whatever scalar confidence signal is available,
and only consults ``SegregativityRouter.route()`` -- separately, given a
caller-built ``Gamma_alpha(x)`` -- to decide *which* expert, when the
first decision was "escalate":

    decision = calibrator.decide(signal)
    if decision.action == "escalate":
        routing = router.route(candidate_set)
        if routing.expert is not None:
            route_to(routing.expert)
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExpertAssessment:
    """One expert's historical assessment dataset ``Y_k``.

    ``predictions[i]``/``truths[i]`` are that expert's i-th past
    prediction and the corresponding ground truth -- paired, not
    independently sampled.
    """

    predictions: Sequence[Hashable]
    truths: Sequence[Hashable]
    cost: float | None = None
    """Optional cost figure, only consulted when ``tie_break='cheapest'``
    (see ``SegregativityRouter``). ``None`` means "unknown" -- a tie
    involving this expert under ``tie_break='cheapest'`` raises rather
    than silently treating unknown cost as zero or infinite."""

    def __post_init__(self) -> None:
        if len(self.predictions) != len(self.truths):
            raise ValueError(
                f"predictions ({len(self.predictions)}) and truths "
                f"({len(self.truths)}) must be the same length"
            )


@dataclass(frozen=True)
class RoutingResult:
    """Outcome of ``SegregativityRouter.route()``."""

    expert: str | None
    """The chosen expert's name, or ``None`` meaning "act autonomously,
    no expert needed" (candidate set was a singleton, or the APS/RAPS
    empty-set branch fired)."""

    segregativity_scores: dict[str, float]
    """ς_k per expert considered for this decision. Empty when
    ``expert is None`` because the candidate set was a singleton (no
    routing computation was needed)."""

    restricted_set_sizes: dict[str, int]
    """``|Y_check_k|`` per expert -- diagnostic: a near-zero denominator
    means ς_k was computed from little or no evidence, not that the
    expert is actually unreliable."""

    fallback_used: bool
    """Whether the empty-candidate-set branch fired (LAC unrestricted
    fallback, or APS/RAPS accept-without-deferral)."""

    message: str


def _accuracy(
    predictions: Sequence[Hashable], truths: Sequence[Hashable]
) -> float:
    n = len(predictions)
    if n == 0:
        return 0.0
    return sum(1 for p, t in zip(predictions, truths) if p == t) / n


def _argmax_with_ties(scores: Mapping[str, float]) -> list[str]:
    if not scores:
        return []
    best = max(scores.values())
    return sorted(
        name for name, s in scores.items() if math.isclose(s, best, rel_tol=1e-9, abs_tol=1e-12)
    )


class SegregativityRouter:
    """Route an ambiguous case to the expert with the best track record on
    the specific labels currently in play -- see the module docstring for
    the full mechanism and citation.

    Stateless per call except for ``experts``, which can be freely mutated
    between ``route()`` calls via ``add_expert``/``remove_expert`` -- the
    concrete, testable form of the source paper's "no retraining, experts
    can be added or removed at test time" claim (see
    ``tests/unit/test_routing_segregativity.py``'s plug-and-play test).
    """

    def __init__(
        self,
        experts: Mapping[str, ExpertAssessment],
        scoring_family: str = "lac",
        tie_break: str = "most_accurate_overall",
        rng: np.random.Generator | None = None,
    ) -> None:
        if scoring_family not in ("lac", "aps_raps"):
            raise ValueError(
                f"scoring_family must be 'lac' or 'aps_raps', got {scoring_family!r}"
            )
        if tie_break not in ("most_accurate_overall", "random", "cheapest"):
            raise ValueError(
                "tie_break must be 'most_accurate_overall', 'random', or "
                f"'cheapest', got {tie_break!r}"
            )
        if not experts:
            raise ValueError("experts must be non-empty")
        self.experts: dict[str, ExpertAssessment] = dict(experts)
        self.scoring_family = scoring_family
        self.tie_break = tie_break
        self._rng = rng if rng is not None else np.random.default_rng()

    def add_expert(self, name: str, assessment: ExpertAssessment) -> None:
        """Add (or replace) an expert's assessment data -- no retraining,
        no effect on any other expert's data or any past routing result."""
        self.experts[name] = assessment

    def remove_expert(self, name: str) -> None:
        """Remove an expert from consideration -- no retraining, no effect
        on remaining experts' data."""
        del self.experts[name]

    def route(
        self,
        candidate_set: Sequence[Hashable],
        model_prediction: Hashable | None = None,
    ) -> RoutingResult:
        """Decide whether to act autonomously or route to an expert.

        Parameters
        ----------
        candidate_set:
            The caller-supplied ``Gamma_alpha(x)`` -- a conformal
            prediction set of candidate labels for the current case.
            DeferGuard does not build this (see module docstring).
        model_prediction:
            The model's own point prediction, used only when
            ``candidate_set`` is empty under ``scoring_family='aps_raps'``
            (accepted without deferral in that branch, per the paper).
            Unused otherwise.
        """
        unique_candidates = set(candidate_set)

        if len(unique_candidates) == 1:
            return RoutingResult(
                expert=None,
                segregativity_scores={},
                restricted_set_sizes={},
                fallback_used=False,
                message="Candidate set is a singleton: acting autonomously, no expert needed.",
            )

        if len(unique_candidates) == 0:
            return self._route_empty_set(model_prediction)

        return self._route_ambiguous(unique_candidates)

    def _route_ambiguous(self, candidate_set: set) -> RoutingResult:
        scores: dict[str, float] = {}
        sizes: dict[str, int] = {}
        for name, assessment in self.experts.items():
            restricted_preds = []
            restricted_truths = []
            for p, t in zip(assessment.predictions, assessment.truths):
                if p in candidate_set and t in candidate_set:
                    restricted_preds.append(p)
                    restricted_truths.append(t)
            sizes[name] = len(restricted_preds)
            scores[name] = _accuracy(restricted_preds, restricted_truths)

        winners = _argmax_with_ties(scores)
        if len(winners) == 1:
            chosen = winners[0]
            message = (
                f"Routed to {chosen!r} via segregativity (argmax ς_k over "
                f"{len(self.experts)} experts)."
            )
        else:
            chosen = self._break_tie(winners)
            message = (
                f"Tie among {winners} on segregativity; broken via "
                f"tie_break={self.tie_break!r} -> {chosen!r}."
            )
        return RoutingResult(
            expert=chosen,
            segregativity_scores=scores,
            restricted_set_sizes=sizes,
            fallback_used=False,
            message=message,
        )

    def _route_empty_set(self, model_prediction: Hashable | None) -> RoutingResult:
        if self.scoring_family == "aps_raps":
            return RoutingResult(
                expert=None,
                segregativity_scores={},
                restricted_set_sizes={},
                fallback_used=True,
                message=(
                    "Empty candidate set under APS/RAPS signals high model confidence: "
                    "accepting the model's prediction without deferral."
                ),
            )

        # LAC: empty set signals ambiguity -- fall back to each expert's
        # UNRESTRICTED accuracy (Y_check_k := Y_k, per the module docstring).
        scores = {name: _accuracy(a.predictions, a.truths) for name, a in self.experts.items()}
        sizes = {name: len(a.predictions) for name, a in self.experts.items()}
        winners = _argmax_with_ties(scores)
        chosen = winners[0] if len(winners) == 1 else self._break_tie(winners)
        return RoutingResult(
            expert=chosen,
            segregativity_scores=scores,
            restricted_set_sizes=sizes,
            fallback_used=True,
            message=(
                "Empty candidate set under LAC signals ambiguity: falling back to "
                f"unrestricted accuracy, routed to {chosen!r}."
            ),
        )

    def _break_tie(self, tied_names: list[str]) -> str:
        if self.tie_break == "random":
            idx = int(self._rng.integers(0, len(tied_names)))
            return tied_names[idx]  # tied_names already sorted -> deterministic given a seeded rng

        if self.tie_break == "cheapest":
            costs = {name: self.experts[name].cost for name in tied_names}
            missing = [name for name, c in costs.items() if c is None]
            if missing:
                raise ValueError(
                    f"tie_break='cheapest' requires a cost on every tied expert's "
                    f"ExpertAssessment; missing for: {missing}"
                )
            min_cost = min(costs.values())
            return sorted(name for name, c in costs.items() if c == min_cost)[0]

        # "most_accurate_overall": unrestricted accuracy among the tied experts.
        overall = {
            name: _accuracy(self.experts[name].predictions, self.experts[name].truths)
            for name in tied_names
        }
        return _argmax_with_ties(overall)[0]
