"""Drift monitoring and observability exports (Phase 2/4).

``drift.py`` compares the live "act" error rate (once delayed ground truth
is available) against the calibrated target and warns when recalibration
may be due. It is a monitoring signal only -- it never recalibrates
anything itself. OpenTelemetry span export is Phase 4.
"""

from deferguard.telemetry.drift import (
    DriftReport,
    DriftWarning,
    check_drift,
    check_drift_from_audit_log,
    load_act_records,
)

__all__ = [
    "DriftReport",
    "DriftWarning",
    "check_drift",
    "check_drift_from_audit_log",
    "load_act_records",
]
