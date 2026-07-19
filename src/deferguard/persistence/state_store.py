"""Calibration state persistence: local JSON, no network dependency.

Spec section 4.5: "Calibration state (threshold, alpha, n_calibration,
calibrated_at, method, and a hash of the calibration set for
reproducibility) persisted to a local JSON or SQLite file." JSON is
sufficient for a single calibration-state record and keeps Phase 1
dependency-free; SQLite is not needed until the audit log (a growing,
append-only sequence of records) or multi-calibrator storage arrives.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_state(state: dict[str, Any], path: str | Path) -> None:
    """Write calibration state to ``path`` as pretty-printed JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")


def load_state(path: str | Path) -> dict[str, Any]:
    """Read calibration state from ``path``.

    Raises ``FileNotFoundError`` with a clear message if the file is
    missing, rather than letting a bare stack trace surface.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No calibration state found at {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
