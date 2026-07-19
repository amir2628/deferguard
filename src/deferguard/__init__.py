"""DeferGuard: calibrated act-vs-escalate decisions with a statistical guarantee.

    from deferguard import Calibrator, CalibrationExample

    calibrator = Calibrator(alpha=0.05)
    calibrator.fit(calibration_set)
    decision = calibrator.decide(signal=0.83)
"""

from deferguard.core.calibrator import Calibrator, CalibratorNotFittedError
from deferguard.core.decision import CalibrationExample, DeferDecision
from deferguard.core.validation import InsufficientCalibrationDataError, MonotonicityWarning

__version__ = "0.1.0"

__all__ = [
    "Calibrator",
    "CalibrationExample",
    "DeferDecision",
    "CalibratorNotFittedError",
    "InsufficientCalibrationDataError",
    "MonotonicityWarning",
    "__version__",
]
