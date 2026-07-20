"""Unit tests for routing.segregativity.SegregativityRouter.

Hand-computed cases exercise Eq. 2/3 of Bary, Macq & Petit (arXiv:2509.12573)
directly: segregativity is expert accuracy restricted to the sub-region of
the label space in Gamma_alpha(x). The routing tests below construct small,
fully-worked examples so the expected segregativity scores can be verified
by hand (given in each test's docstring) rather than re-deriving the
production code's own logic -- the same independent-oracle discipline used
throughout this project (see core/risk_control.py's docstring and
tests/unit/test_risk_control.py).

Also covers the tied-score edge case (multiple experts with identical
segregativity) -- the analogous "many things share an identical value"
failure mode that caused the real check_monotonicity bug (see
CHANGELOG.md) -- and the plug-and-play (no retraining) claim, matching the
project's existing test discipline for Calibrator.recalibrate().
"""

from __future__ import annotations

import numpy as np
import pytest

from deferguard.routing.segregativity import (
    ExpertAssessment,
    SegregativityRouter,
)


class TestSingletonAndEmptyCandidateSet:
    def test_singleton_candidate_set_means_act_autonomously(self) -> None:
        router = SegregativityRouter(
            {"A": ExpertAssessment(predictions=["x"], truths=["x"])}
        )
        result = router.route(["cat"])
        assert result.expert is None
        assert result.segregativity_scores == {}
        assert not result.fallback_used

    def test_empty_candidate_set_lac_falls_back_to_unrestricted_accuracy(self) -> None:
        # A: (cat,cat)T (dog,cat)F (cat,cat)T (bird,bird)T -> 3/4 = 0.75.
        # B: (dog,cat)F (dog,cat)F (cat,cat)T (cat,bird)F -> 1/4 = 0.25.
        # Empty set under LAC should route to A via UNRESTRICTED accuracy
        # (Y_check_k := Y_k).
        router = SegregativityRouter(
            {
                "A": ExpertAssessment(
                    predictions=["cat", "dog", "cat", "bird"],
                    truths=["cat", "cat", "cat", "bird"],
                ),
                "B": ExpertAssessment(
                    predictions=["dog", "dog", "cat", "cat"],
                    truths=["cat", "cat", "cat", "bird"],
                ),
            },
            scoring_family="lac",
        )
        result = router.route([])
        assert result.fallback_used
        assert result.expert == "A"
        assert result.segregativity_scores["A"] == pytest.approx(0.75)
        assert result.segregativity_scores["B"] == pytest.approx(0.25)

    def test_empty_candidate_set_aps_raps_accepts_model_prediction(self) -> None:
        router = SegregativityRouter(
            {"A": ExpertAssessment(predictions=["x"], truths=["y"])},
            scoring_family="aps_raps",
        )
        result = router.route([], model_prediction="whatever")
        assert result.expert is None
        assert result.fallback_used
        assert "without deferral" in result.message


class TestHandComputedSegregativity:
    """Fixture: candidate_set = {"cat", "dog"} (the model is unsure between
    these two). Expert A's assessment data:
        (cat,cat) (dog,cat) (cat,cat) (bird,bird) (dog,dog)
    Restricting to pairs where BOTH prediction and truth are in
    {"cat","dog"} (Eq. 2) drops (bird,bird): Y_check_A has 4 pairs
    [(cat,cat),(dog,cat),(cat,cat),(dog,dog)], 3/4 correct -> ς_A = 0.75.

    Expert B's data: (dog,cat) (dog,cat) (cat,dog) (bird,bird).
    Restricted (drop (bird,bird)): [(dog,cat),(dog,cat),(cat,dog)],
    0/3 correct -> ς_B = 0.0.

    Expected: route to A, ς_A=0.75, ς_B=0.0, restricted sizes 4 and 3.
    """

    def test_restriction_and_segregativity_match_hand_computation(self) -> None:
        router = SegregativityRouter(
            {
                "A": ExpertAssessment(
                    predictions=["cat", "dog", "cat", "bird", "dog"],
                    truths=["cat", "cat", "cat", "bird", "dog"],
                ),
                "B": ExpertAssessment(
                    predictions=["dog", "dog", "cat", "bird"],
                    truths=["cat", "cat", "dog", "bird"],
                ),
            }
        )
        result = router.route(["cat", "dog"])
        assert result.expert == "A"
        assert result.segregativity_scores["A"] == pytest.approx(0.75)
        assert result.segregativity_scores["B"] == pytest.approx(0.0)
        assert result.restricted_set_sizes["A"] == 4
        assert result.restricted_set_sizes["B"] == 3

    def test_empty_restricted_set_defaults_to_zero_not_error(self) -> None:
        # Expert C's assessment data never touches "cat" or "dog" at all --
        # Y_check_C is empty. Eq. 3's convention: ς_C := 0, not a crash.
        router = SegregativityRouter(
            {
                "A": ExpertAssessment(predictions=["cat"], truths=["cat"]),
                "C": ExpertAssessment(predictions=["bird"], truths=["bird"]),
            }
        )
        result = router.route(["cat", "dog"])
        assert result.segregativity_scores["C"] == 0.0
        assert result.restricted_set_sizes["C"] == 0
        assert result.expert == "A"


class TestTieBreaking:
    def _tied_experts(self) -> dict[str, ExpertAssessment]:
        # Both experts: 1/2 correct restricted to {"cat","dog"} -> tied at ς=0.5.
        return {
            "A": ExpertAssessment(predictions=["cat", "dog"], truths=["cat", "cat"], cost=5.0),
            "B": ExpertAssessment(predictions=["dog", "dog"], truths=["cat", "dog"], cost=1.0),
        }

    def test_most_accurate_overall_tiebreak_is_deterministic(self) -> None:
        # Restricted scores tie at 0.5 each. Unrestricted (overall) accuracy:
        # A = 1/2 = 0.5, B = 1/2 = 0.5 -- ALSO tied. Final tiebreak falls to
        # sorted-name order ("A" < "B") for full determinism.
        router = SegregativityRouter(self._tied_experts(), tie_break="most_accurate_overall")
        result = router.route(["cat", "dog"])
        assert result.segregativity_scores["A"] == pytest.approx(0.5)
        assert result.segregativity_scores["B"] == pytest.approx(0.5)
        assert result.expert == "A"
        assert "Tie among" in result.message

    def test_cheapest_tiebreak_picks_lower_cost_expert(self) -> None:
        router = SegregativityRouter(self._tied_experts(), tie_break="cheapest")
        result = router.route(["cat", "dog"])
        assert result.expert == "B"  # cost=1.0 < cost=5.0

    def test_cheapest_tiebreak_without_cost_raises(self) -> None:
        experts = {
            "A": ExpertAssessment(predictions=["cat", "dog"], truths=["cat", "cat"]),
            "B": ExpertAssessment(predictions=["dog", "dog"], truths=["cat", "dog"]),
        }
        router = SegregativityRouter(experts, tie_break="cheapest")
        with pytest.raises(ValueError, match="cheapest"):
            router.route(["cat", "dog"])

    def test_random_tiebreak_is_deterministic_given_seeded_rng(self) -> None:
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        router1 = SegregativityRouter(self._tied_experts(), tie_break="random", rng=rng1)
        router2 = SegregativityRouter(self._tied_experts(), tie_break="random", rng=rng2)
        result1 = router1.route(["cat", "dog"])
        result2 = router2.route(["cat", "dog"])
        assert result1.expert == result2.expert  # same seed -> same tie-break choice
        assert result1.expert in ("A", "B")


class TestPlugAndPlayNoRetraining:
    """Concrete, testable form of the paper's "experts can be added to or
    removed from the pool at test time... eliminates the need for costly
    retraining" claim -- mirrors Calibrator.recalibrate()'s
    bare-floats-and-booleans test in tests/unit/test_calibrator.py."""

    def test_add_expert_between_calls_with_no_effect_on_others(self) -> None:
        router = SegregativityRouter(
            {"A": ExpertAssessment(predictions=["cat"], truths=["dog"])}
        )
        before = router.route(["cat", "dog"])
        assert before.expert == "A"  # only expert, however bad

        router.add_expert("B", ExpertAssessment(predictions=["cat", "dog"], truths=["cat", "dog"]))
        after = router.route(["cat", "dog"])
        assert after.expert == "B"  # strictly better, newly added, no retraining
        assert after.segregativity_scores["A"] == before.segregativity_scores["A"]

    def test_remove_expert_between_calls(self) -> None:
        router = SegregativityRouter(
            {
                "A": ExpertAssessment(predictions=["cat"], truths=["cat"]),
                "B": ExpertAssessment(predictions=["dog"], truths=["dog"]),
            }
        )
        assert "B" in router.route(["cat", "dog"]).segregativity_scores
        router.remove_expert("B")
        result = router.route(["cat", "dog"])
        assert "B" not in result.segregativity_scores
        assert result.expert == "A"


class TestInvalidConstruction:
    def test_empty_experts_raises(self) -> None:
        with pytest.raises(ValueError, match="experts"):
            SegregativityRouter({})

    def test_unknown_scoring_family_raises(self) -> None:
        with pytest.raises(ValueError, match="scoring_family"):
            SegregativityRouter(
                {"A": ExpertAssessment(predictions=["x"], truths=["x"])},
                scoring_family="bogus",
            )

    def test_unknown_tie_break_raises(self) -> None:
        with pytest.raises(ValueError, match="tie_break"):
            SegregativityRouter(
                {"A": ExpertAssessment(predictions=["x"], truths=["x"])},
                tie_break="bogus",
            )

    def test_mismatched_prediction_truth_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            ExpertAssessment(predictions=["x", "y"], truths=["x"])
