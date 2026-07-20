"""Data model (spec section 4.2) and guarantee-text rendering.

``CalibrationExample`` and ``DeferDecision`` are the two public pydantic
models. Guarantee-text rendering lives here too, next to the model it
populates, and always states the exchangeability assumption in plain
language (design constraint from spec section 4.1: "never present a bare
number without the exchangeability caveat").
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from deferguard.core.validation import EXCHANGEABILITY_ASSUMPTION_TEXT


class CalibrationExample(BaseModel):
    """One historical (signal, ground-truth) pair used to calibrate a threshold."""

    signal: float = Field(description="Confidence signal; higher = more confident the action is correct.")
    correct: bool = Field(description="Ground truth: was acting autonomously the right call?")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional: category, source, timestamp, etc. Unused by core Phase 1 "
        "calibration; used by core.group_calibrator.GroupCalibrator (Phase 3) for "
        "group/conditional coverage.",
    )


class DeferDecision(BaseModel):
    """The outcome of ``Calibrator.decide()`` for one runtime signal."""

    action: Literal["act", "escalate"]
    signal: float
    threshold: float
    alpha: float
    n_calibration: int
    guarantee: str
    calibrated_at: datetime
    max_escalation_rate: float | None = None
    """Phase 3 cost-aware calibration: the escalation-rate budget this
    decision was calibrated under, if any. ``None`` when cost-aware
    calibration was not requested."""
    escalation_rate: float | None = None
    """Phase 3 cost-aware calibration: the achieved escalation rate
    (1 - n_act/n_calibration) at the calibrated threshold, if
    ``max_escalation_rate`` was requested and satisfiable. ``None`` when
    cost-aware calibration was not requested or the search failed closed."""


def render_guarantee(
    *,
    alpha: float,
    n_calibration: int,
    calibrated_at: datetime,
    achieved: bool,
    method: str = "Conformal Risk Control",
    max_escalation_rate: float | None = None,
    escalation_rate: float | None = None,
    conflict: bool = False,
    alpha_only_n_act: int | None = None,
) -> str:
    """Render the plain-language guarantee string attached to every decision.

    When the calibration achieved its target (``achieved=True``), this
    states the positive guarantee. When it did not (the threshold search
    could not certify ``alpha`` from the available data and fell back to
    "escalate everything"), this says so explicitly rather than silently
    printing a number that was never actually certified.

    The guarantee stated here is *training-conditional* (a high-probability
    statement about this specific calibration), not merely marginal (an
    average over hypothetical re-calibrations) -- see
    ``core.risk_control``'s module docstring for why Phase 1 deliberately
    targets this stronger guarantee type, and what it costs in required
    calibration-set size.

    Phase 3 cost-aware calibration (``max_escalation_rate`` not ``None``):
    the same honesty discipline extends to the escalation-rate budget. When
    both alpha and the budget were satisfied, the achieved escalation rate
    is stated alongside the error-rate guarantee. When they conflict (alpha
    was achievable alone but not within the budget --
    ``core.risk_control``'s ``ThresholdResult.conflict``), this says so by
    name and states what escalation rate alpha alone would have required
    (``alpha_only_n_act``), rather than silently favoring one target over
    the other -- DeferGuard still fails closed (escalates everything) in
    this case, exactly like the plain uncertified-alpha case, but the
    *reason* given to the caller is specific enough to act on.
    """
    calibrated_date = calibrated_at.date().isoformat()
    if achieved:
        guarantee = (
            f"With probability at least {1 - alpha:.1%} over this calibration draw, "
            f"at most {alpha:.1%} of ACT decisions are wrong, {EXCHANGEABILITY_ASSUMPTION_TEXT} "
            f"Calibrated with {method} on n={n_calibration} examples on {calibrated_date}."
        )
        if max_escalation_rate is not None and escalation_rate is not None:
            guarantee += (
                f" Escalation-rate budget of at most {max_escalation_rate:.1%} was also "
                f"satisfied: this threshold escalates {escalation_rate:.1%} of calibration "
                "examples."
            )
        return guarantee

    if max_escalation_rate is not None and conflict:
        return (
            f"Alpha={alpha} was achievable on its own (it would have required escalating "
            f"{1 - alpha_only_n_act / n_calibration:.1%} of examples), but not simultaneously "
            f"with the {max_escalation_rate:.1%} escalation-rate budget: no threshold in this "
            "calibration set satisfies both. DeferGuard is escalating everything rather than "
            "silently favoring the error-rate target over the budget or vice versa. Raise "
            "alpha, loosen the escalation-rate budget, or collect more calibration data. "
            f"Calibrated with {method} on n={n_calibration} examples on {calibrated_date}."
        )

    return (
        f"No threshold in this calibration set could certify (with probability at least "
        f"{1 - alpha:.1%}) that at most {alpha:.1%} of ACT decisions would be wrong, even "
        "before considering exchangeability. DeferGuard is escalating everything rather than "
        f"presenting an uncertified number. Calibrated with {method} on n={n_calibration} "
        f"examples on {calibrated_date}. Collect more calibration data, raise alpha, or "
        "investigate whether the signal is actually informative (see the monotonicity check)."
    )
