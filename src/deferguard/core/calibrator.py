"""``Calibrator``: the public API tying risk_control + validation + decision together.

See spec section 4.1 for the intended usage shape::

    calibrator = Calibrator(alpha=0.05, method="crc")
    calibrator.fit(calibration_set)
    calibrator.save("calibration.json")

    calibrator = Calibrator.load("calibration.json")
    decision = calibrator.decide(signal=0.83)
    calibrator.recalibrate(new_batch)
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from deferguard.core.decision import CalibrationExample, DeferDecision, render_guarantee
from deferguard.core.risk_control import ConformalRiskControl, RiskControlMethod, ThresholdResult
from deferguard.core.validation import (
    DEFAULT_SAFETY_MULTIPLIER,
    MonotonicityCheckResult,
    check_distribution_shift,
    check_minimum_n,
    check_monotonicity,
    min_n_act_floor,
)
from deferguard.persistence.audit_log import AuditLog

_METHOD_REGISTRY: dict[str, type[RiskControlMethod]] = {
    "crc": ConformalRiskControl,
}


class CalibratorNotFittedError(Exception):
    """Raised by ``decide()`` before ``fit()``/``load()`` has been called."""


def _hash_calibration_set(examples: list[CalibrationExample]) -> str:
    """Stable hash of a calibration set, for the reproducibility record in
    persisted state (spec section 4.5). Order-sensitive and metadata-free
    (metadata is not part of what the threshold depends on)."""
    payload = json.dumps(
        [[round(ex.signal, 12), bool(ex.correct)] for ex in examples],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Calibrator:
    """Calibrates and applies an act-vs-escalate threshold with a CRC guarantee."""

    def __init__(
        self,
        alpha: float,
        method: str = "crc",
        safety_multiplier: float = DEFAULT_SAFETY_MULTIPLIER,
        audit_log_path: str | Path | None = None,
        max_escalation_rate: float | None = None,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if method not in _METHOD_REGISTRY:
            raise ValueError(
                f"Unknown method {method!r}; available methods: {sorted(_METHOD_REGISTRY)}"
            )
        if max_escalation_rate is not None and not (0.0 <= max_escalation_rate <= 1.0):
            raise ValueError(
                f"max_escalation_rate must be in [0, 1], got {max_escalation_rate}"
            )
        self.alpha = alpha
        self.method = method
        self.safety_multiplier = safety_multiplier
        # Phase 3 cost-aware calibration: optional cap on the escalation
        # rate, in addition to the alpha error-rate target -- see
        # core.risk_control's module docstring for the mechanism and the
        # conflict behavior when alpha and this budget can't both be
        # satisfied. None (default) preserves pre-Phase-3 behavior exactly.
        self.max_escalation_rate = max_escalation_rate
        self._risk_control: RiskControlMethod = _METHOD_REGISTRY[method]()
        self._audit_log = AuditLog(audit_log_path) if audit_log_path else None

        self._threshold: float | None = None
        self._achieved: bool | None = None
        self._n_calibration: int | None = None
        self._n_act: int | None = None
        self._calibrated_at: datetime | None = None
        self._calibration_hash: str | None = None
        self._monotonicity_check: MonotonicityCheckResult | None = None
        self._calibration_signals: np.ndarray | None = None
        self._threshold_result: ThresholdResult | None = None

    # -- fitting -----------------------------------------------------------

    def fit(self, calibration_set: list[CalibrationExample]) -> "Calibrator":
        """Calibrate a threshold from historical (signal, correct) pairs.

        Raises ``InsufficientCalibrationDataError`` (from
        ``core.validation``) rather than silently producing a meaningless
        threshold if the set is too small for ``alpha``. Warns via
        ``MonotonicityWarning`` (does not raise) if higher signal does not
        empirically correlate with higher correctness.

        If ``max_escalation_rate`` was set at construction, this runs the
        cost-aware search in ``core.risk_control``, which searches the grid
        twice (once unconstrained, once budget-constrained) to be able to
        report a genuine alpha-vs-budget conflict rather than silently
        resolving it -- roughly doubling this call's cost relative to
        ordinary (budget-less) fitting. See ``core.risk_control``'s module
        docstring for the full mechanism.
        """
        n = len(calibration_set)
        check_minimum_n(n, self.alpha, self.safety_multiplier)

        signals = np.array([ex.signal for ex in calibration_set], dtype=float)
        correct = np.array([ex.correct for ex in calibration_set], dtype=bool)
        losses = (~correct).astype(float)

        monotonicity = check_monotonicity(signals, correct)

        # Start the threshold-search grid at the bare theoretical floor
        # (core.validation.min_n_act_floor) -- the smallest act-set size
        # that could ever certify alpha even with zero observed errors.
        # This concentrates the search's limited grid points (see
        # core.risk_control.N_GRID_POINTS) in the range where success is
        # actually possible, instead of wasting them on act-set sizes that
        # are hopeless regardless of how clean the data is.
        min_n_act = min_n_act_floor(self.alpha)
        result = self._risk_control.select_threshold(
            signals, losses, self.alpha, min_n_act=min_n_act,
            max_escalation_rate=self.max_escalation_rate,
        )

        self._threshold = result.threshold
        self._achieved = result.achieved
        self._n_calibration = n
        self._n_act = result.n_act
        self._calibrated_at = datetime.now(timezone.utc)
        self._calibration_hash = _hash_calibration_set(calibration_set)
        self._monotonicity_check = monotonicity
        self._calibration_signals = signals
        self._threshold_result = result
        return self

    def recalibrate(self, new_batch: list[CalibrationExample]) -> "Calibrator":
        """Recompute the threshold from a fresh batch of (signal, correct) pairs.

        This is a cheap, stateless recomputation -- equivalent to calling
        ``fit()`` again -- with no model retraining and no dependency on how
        the signal itself was produced (spec section 4.4). If a previous
        calibration exists, this also runs ``check_distribution_shift``
        between the old and new signal distributions as a best-effort
        exchangeability proxy (warns, does not block recalibration).
        """
        if self._calibration_signals is not None:
            new_signals = np.array([ex.signal for ex in new_batch], dtype=float)
            if len(new_signals) >= 2 and len(self._calibration_signals) >= 2:
                check_distribution_shift(self._calibration_signals, new_signals)
        return self.fit(new_batch)

    # -- deciding ------------------------------------------------------

    def decide(self, signal: float) -> DeferDecision:
        """Return an act/escalate decision for a single runtime signal."""
        if self._threshold is None or self._calibrated_at is None:
            raise CalibratorNotFittedError(
                "Calibrator has not been fitted; call .fit() or .load() first."
            )

        action = "act" if signal >= self._threshold else "escalate"

        # Phase 3 cost-aware calibration: achieved escalation rate is only
        # meaningful when the threshold was actually certified.
        escalation_rate = None
        if self._achieved and self.max_escalation_rate is not None:
            escalation_rate = 1.0 - (self._n_act / self._n_calibration)

        threshold_result = self._threshold_result
        guarantee = render_guarantee(
            alpha=self.alpha,
            n_calibration=self._n_calibration,
            calibrated_at=self._calibrated_at,
            achieved=bool(self._achieved),
            max_escalation_rate=self.max_escalation_rate,
            escalation_rate=escalation_rate,
            conflict=bool(threshold_result.conflict) if threshold_result else False,
            alpha_only_n_act=threshold_result.alpha_only_n_act if threshold_result else None,
        )
        decision = DeferDecision(
            action=action,
            signal=signal,
            threshold=self._threshold,
            alpha=self.alpha,
            n_calibration=self._n_calibration,
            guarantee=guarantee,
            calibrated_at=self._calibrated_at,
            max_escalation_rate=self.max_escalation_rate,
            escalation_rate=escalation_rate,
        )
        if self._audit_log is not None:
            self._audit_log.append(decision)
        return decision

    def recommend_alpha(self) -> float | None:
        """Tightest alpha the current calibration set size would support.

        Uses the size of the most recent ``fit()``/``recalibrate()`` call;
        raises if the calibrator has not been fitted yet.
        """
        from deferguard.core.validation import recommend_alpha as _recommend_alpha

        if self._n_calibration is None:
            raise CalibratorNotFittedError(
                "Calibrator has not been fitted; call .fit() first."
            )
        return _recommend_alpha(self._n_calibration, self.safety_multiplier)

    # -- introspection -------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        return self._threshold is not None

    @property
    def threshold(self) -> float:
        self._require_fitted()
        return self._threshold

    @property
    def achieved(self) -> bool:
        self._require_fitted()
        return bool(self._achieved)

    @property
    def n_calibration(self) -> int:
        self._require_fitted()
        return self._n_calibration

    @property
    def n_act(self) -> int:
        self._require_fitted()
        return self._n_act

    @property
    def calibrated_at(self) -> datetime:
        self._require_fitted()
        return self._calibrated_at

    @property
    def monotonicity_check(self) -> MonotonicityCheckResult:
        self._require_fitted()
        return self._monotonicity_check

    @property
    def calibration_hash(self) -> str:
        self._require_fitted()
        return self._calibration_hash

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise CalibratorNotFittedError(
                "Calibrator has not been fitted; call .fit() or .load() first."
            )

    # -- persistence -----------------------------------------------------

    def to_state_dict(self) -> dict[str, Any]:
        self._require_fitted()
        state = {
            "alpha": self.alpha,
            "method": self.method,
            "safety_multiplier": self.safety_multiplier,
            "threshold": self._threshold,
            "achieved": self._achieved,
            "n_calibration": self._n_calibration,
            "n_act": self._n_act,
            "calibrated_at": self._calibrated_at.isoformat(),
            "calibration_hash": self._calibration_hash,
            "monotonicity": {
                "is_monotonic": self._monotonicity_check.is_monotonic,
                "spearman_rho": self._monotonicity_check.spearman_rho,
                "spearman_pvalue": self._monotonicity_check.spearman_pvalue,
                "inversion_fraction": self._monotonicity_check.inversion_fraction,
            },
        }
        # Phase 3 cost-aware calibration: persisted so a loaded calibrator's
        # decide() can still render the specific conflict diagnosis (see
        # render_guarantee) rather than falling back to the generic
        # uncertified-alpha message once the conflict detail is gone.
        if self.max_escalation_rate is not None:
            state["max_escalation_rate"] = self.max_escalation_rate
            state["conflict"] = bool(self._threshold_result.conflict)
            state["alpha_only_n_act"] = self._threshold_result.alpha_only_n_act
        return state

    def save(self, path: str | Path) -> None:
        """Persist calibration state to a local JSON file. No network dependency."""
        from deferguard.persistence.state_store import save_state

        save_state(self.to_state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, audit_log_path: str | Path | None = None) -> "Calibrator":
        """Load a previously saved calibration state."""
        from deferguard.persistence.state_store import load_state

        state = load_state(path)
        calibrator = cls(
            alpha=state["alpha"],
            method=state["method"],
            safety_multiplier=state["safety_multiplier"],
            audit_log_path=audit_log_path,
            max_escalation_rate=state.get("max_escalation_rate"),
        )
        calibrator._threshold = state["threshold"]
        calibrator._achieved = state["achieved"]
        calibrator._n_calibration = state["n_calibration"]
        calibrator._n_act = state["n_act"]
        calibrator._calibrated_at = datetime.fromisoformat(state["calibrated_at"])
        calibrator._calibration_hash = state["calibration_hash"]
        mono = state["monotonicity"]
        calibrator._monotonicity_check = MonotonicityCheckResult(
            is_monotonic=mono["is_monotonic"],
            spearman_rho=mono["spearman_rho"],
            spearman_pvalue=mono["spearman_pvalue"],
            n_bins=0,
            inversion_fraction=mono["inversion_fraction"],
            message="(reconstructed from saved state; per-bin detail not persisted)",
        )
        if calibrator.max_escalation_rate is not None:
            calibrator._threshold_result = ThresholdResult(
                threshold=state["threshold"],
                achieved=state["achieved"],
                n_act=state["n_act"],
                empirical_risk=math.nan,
                corrected_risk=math.nan,
                max_escalation_rate=calibrator.max_escalation_rate,
                conflict=state.get("conflict", False),
                alpha_only_n_act=state.get("alpha_only_n_act"),
            )
        return calibrator
