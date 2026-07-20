"""``GroupCalibrator``: per-group act-vs-escalate calibration with an exact,
finite-sample, per-group guarantee.

Method and citation
--------------------
Vovk, "Conditional Validity of Inductive Conformal Predictors," ACML 2012 /
PMLR vol. 25:475-490 (journal version: *Machine Learning* 92:349-376, 2013;
arXiv:1209.2673). Section 4's "conditional ICP" (what "Mondrian conformal
prediction" -- Vovk, Lindsay, Nouretdinov & Gammerman 2003; Vovk, Gammerman
& Shafer, *Algorithmic Learning in a Random World*, 2005/2022 -- reduces to
in its general, rigorous form) partitions the calibration set by a taxonomy
function K and calibrates using *only* the calibration examples sharing a
test point's category. Proposition 3 there proves an exact, finite-sample
guarantee *per category simultaneously*: conditional on its category, the
true error rate of a conditional ICP does not exceed the target level, for
every category at once -- strictly stronger than DeferGuard's Phase 1
marginal (whole-population) guarantee, at the cost of splitting the
calibration budget across categories (see "How much data do you need per
group" below).

Why this needed no new statistical derivation
-----------------------------------------------
Vovk's mechanism is "partition by category, then calibrate independently
*within each partition using the same underlying method*" -- it is not a
new selection rule, it is the *existing* rule applied once per category
instead of once globally. ``GroupCalibrator`` therefore does not derive a
new minimum-n formula, a new threshold-search algorithm, or a new
confidence bound: it constructs one ordinary, unmodified
``core.calibrator.Calibrator`` per group value found in
``CalibrationExample.metadata[group_key]``, and each one independently
gets exactly the same Bonferroni-corrected simultaneous Clopper-Pearson
guarantee (see ``core.risk_control``) that a whole-population ``Calibrator``
would -- just computed on that group's subset. Reusing
``core.validation.derive_minimum_n``/``check_minimum_n`` unchanged, called
once per group via each internal ``Calibrator.fit()``, is not a
simplification of Vovk's method -- it *is* Vovk's method, faithfully
applied to DeferGuard's existing risk-control engine rather than to
conformal prediction sets/p-values directly.

What this deliberately does NOT promise
-----------------------------------------
Barber, Candès, Ramdas & Tibshirani, "The Limits of Distribution-Free
Conditional Predictive Inference," *Information and Inference* 10(2):
455-482, 2021 (arXiv:1903.04684) prove that exact conditional coverage over
*arbitrary* subgroups, chosen after the fact, is impossible without paying
a trivial-bound cost (their Theorem 2). Their positive result (Section 4,
Theorem 3) is exactly the fixed-finite-partition case implemented here:
group-conditional coverage holds for the groups *you declare at calibration
time* (the distinct values of ``group_key`` present in the calibration
set), not for every possible way of slicing the data afterward. This is
why ``decide()`` raises ``UnknownGroupError`` by default for a group value
that was never part of that fixed partition (see ``unseen_group_policy``)
rather than silently reusing another group's threshold or a pooled one.

How much data do you need per group
--------------------------------------
Each group pays the *same* ``core.validation.derive_minimum_n`` floor a
whole-population ``Calibrator`` would, applied to that group's own subset
-- there is no group-size discount. At the library's default alpha=0.05,
that floor is ~940 examples; alpha=0.1 needs ~390; alpha=0.2 needs ~160
(``core.validation.DEFAULT_SAFETY_MULTIPLIER``). Splitting one calibration
set across K groups multiplies your total data requirement by roughly K --
5 groups at alpha=0.05 means budgeting for ~4700 total labeled examples,
not ~940. Vovk's own informal guidance (2012) is that a category smaller
than "say, 100" is already too small to trust; Barber et al. (2021) give
the formal version (the achievable group class's VC dimension relative to
``delta * n / log^2(n)``). Plan calibration data collection accordingly
*before* deciding how many subgroups to split on.

If your data doesn't comfortably support the number of groups you want,
this module does not do anything about it automatically: Ding, Angelopoulos,
Bates, Jordan & Tibshirani, "Class-Conditional Conformal Prediction with
Many Classes" (NeurIPS 2023, arXiv:2306.09335) propose *clustering*
groups with similar behavior before calibrating at the cluster level
instead of splitting the calibration set K ways -- a real, citable
mitigation for exactly this problem, deliberately deferred rather than
implemented here (see docs/multi_expert_and_conditional_coverage.md and
CHANGELOG.md for why this is future work, not silently out of scope).
"""

from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path
from typing import Literal

from deferguard.core.calibrator import Calibrator
from deferguard.core.decision import CalibrationExample, DeferDecision
from deferguard.core.validation import DEFAULT_SAFETY_MULTIPLIER


class UnknownGroupError(Exception):
    """Raised by ``GroupCalibrator.decide()`` when ``group`` was never seen
    at ``fit()`` time and ``unseen_group_policy="raise"`` (the default).

    Deliberately not silently falling back to another group's threshold or
    a pooled one: per Barber, Candès, Ramdas & Tibshirani (2021), the
    per-group guarantee only holds for the fixed partition declared at
    calibration time (see the module docstring) -- a group outside that
    partition simply isn't covered by anything this class can honestly
    promise. See ``unseen_group_policy="pool_all"`` for an explicit,
    documented opt-in to a weaker fallback.
    """


def _group_audit_path(base: str | Path, group: Hashable) -> Path:
    base = Path(base)
    safe_group = str(group).replace("/", "_").replace("\\", "_")
    return base.with_name(f"{base.stem}.{safe_group}{base.suffix}")


class GroupCalibrator:
    """Per-group act-vs-escalate calibration (Mondrian / label-conditional
    ICP, Vovk 2012) -- see the module docstring for the full derivation.

    Composed entirely from unmodified ``core.calibrator.Calibrator``
    instances, one per distinct value of ``group_key`` found in the
    calibration set's ``CalibrationExample.metadata`` -- ``Calibrator``'s
    own class and public methods are untouched by this module.
    """

    def __init__(
        self,
        alpha: float,
        group_key: str,
        method: str = "crc",
        safety_multiplier: float = DEFAULT_SAFETY_MULTIPLIER,
        max_escalation_rate: float | None = None,
        unseen_group_policy: Literal["raise", "pool_all"] = "raise",
        audit_log_path: str | Path | None = None,
    ) -> None:
        if unseen_group_policy not in ("raise", "pool_all"):
            raise ValueError(
                f"unseen_group_policy must be 'raise' or 'pool_all', got {unseen_group_policy!r}"
            )
        self.alpha = alpha
        self.group_key = group_key
        self.method = method
        self.safety_multiplier = safety_multiplier
        self.max_escalation_rate = max_escalation_rate
        self.unseen_group_policy = unseen_group_policy
        self._audit_log_path = audit_log_path

        self._calibrators: dict[Hashable, Calibrator] = {}
        self._pooled_calibrator: Calibrator | None = None

    def _make_calibrator(self, audit_log_path: str | Path | None) -> Calibrator:
        return Calibrator(
            alpha=self.alpha,
            method=self.method,
            safety_multiplier=self.safety_multiplier,
            max_escalation_rate=self.max_escalation_rate,
            audit_log_path=audit_log_path,
        )

    def fit(self, calibration_set: list[CalibrationExample]) -> "GroupCalibrator":
        """Partition ``calibration_set`` by ``metadata[group_key]`` and
        independently ``fit()`` one ``Calibrator`` per distinct value.

        Raises ``ValueError`` naming the offending examples if any are
        missing ``group_key`` in ``metadata`` -- never silently drops or
        pools them. Raises ``InsufficientCalibrationDataError`` (from the
        per-group ``Calibrator.fit()`` call, unchanged) naming the specific
        under-sized group, not an averaged/pooled failure.
        """
        missing = [i for i, ex in enumerate(calibration_set) if self.group_key not in ex.metadata]
        if missing:
            raise ValueError(
                f"{len(missing)} example(s) are missing metadata[{self.group_key!r}] "
                f"(indices: {missing[:10]}{'...' if len(missing) > 10 else ''}); "
                "every example must declare its group to fit a GroupCalibrator."
            )

        by_group: dict[Hashable, list[CalibrationExample]] = {}
        for ex in calibration_set:
            by_group.setdefault(ex.metadata[self.group_key], []).append(ex)

        calibrators: dict[Hashable, Calibrator] = {}
        for group, examples in by_group.items():
            audit_path = (
                _group_audit_path(self._audit_log_path, group)
                if self._audit_log_path is not None
                else None
            )
            calibrators[group] = self._make_calibrator(audit_path).fit(examples)
        self._calibrators = calibrators

        if self.unseen_group_policy == "pool_all":
            self._pooled_calibrator = self._make_calibrator(
                _group_audit_path(self._audit_log_path, "_pooled")
                if self._audit_log_path is not None
                else None
            ).fit(calibration_set)

        return self

    def recalibrate(self, new_batch: list[CalibrationExample]) -> "GroupCalibrator":
        """Recompute every group's threshold from a fresh batch. Equivalent
        to calling ``fit()`` again -- see ``Calibrator.recalibrate()`` for
        the per-group semantics (cheap, stateless, no model retraining)."""
        return self.fit(new_batch)

    def decide(self, signal: float, group: Hashable) -> DeferDecision:
        """Return an act/escalate decision for ``signal`` within ``group``.

        Raises ``UnknownGroupError`` if ``group`` was never seen at
        ``fit()`` time and ``unseen_group_policy="raise"`` (default) --
        see the module docstring and ``UnknownGroupError`` for why this is
        not a silent fallback. With ``unseen_group_policy="pool_all"``,
        falls back to a marginal (whole-population) calibration for
        unseen groups only, and the returned decision's guarantee text
        still applies (it is an ordinary ``Calibrator.decide()`` call on
        the pooled calibrator) -- but the per-group guarantee this class
        exists for does not cover that decision.
        """
        if group in self._calibrators:
            return self._calibrators[group].decide(signal)
        if self.unseen_group_policy == "pool_all" and self._pooled_calibrator is not None:
            return self._pooled_calibrator.decide(signal)
        raise UnknownGroupError(
            f"Group {group!r} was never seen at fit() time (known groups: "
            f"{sorted(map(str, self._calibrators))}); the per-group guarantee "
            "does not cover it. Either recalibrate including this group, or "
            "construct with unseen_group_policy='pool_all' to opt into a "
            "documented (weaker, marginal) fallback."
        )

    @property
    def groups(self) -> list[Hashable]:
        return sorted(self._calibrators, key=str)

    def calibrator_for(self, group: Hashable) -> Calibrator:
        """Introspection access to the internal per-group ``Calibrator``."""
        if group not in self._calibrators:
            raise UnknownGroupError(f"Group {group!r} was never seen at fit() time.")
        return self._calibrators[group]
