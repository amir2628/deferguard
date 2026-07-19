"""Append-only decision audit log (spec section 4.5).

Every ``Calibrator.decide()`` call can optionally be logged: signal,
action, threshold at decision time, alpha, timestamp. Stored as JSON
Lines (one record per line) so it is append-friendly, human-readable,
and trivially streamable -- this is the format Phase 2's drift monitoring
and post-hoc "was the guarantee actually right" analysis will read from,
so the record shape is deliberately built now even though nothing consumes
it yet beyond the CLI's ``audit`` command.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deferguard.core.decision import DeferDecision


class AuditLog:
    """Append-only JSON Lines log of ``DeferDecision`` records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, decision: "DeferDecision") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "action": decision.action,
            "signal": decision.signal,
            "threshold": decision.threshold,
            "alpha": decision.alpha,
            "n_calibration": decision.n_calibration,
            "calibrated_at": decision.calibrated_at.isoformat(),
            "decided_at": _now_iso(),
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True))
            f.write("\n")

    def read_all(self) -> list[dict[str, Any]]:
        """Read every logged record, in append order. Empty list if the log doesn't exist yet."""
        if not self.path.exists():
            return []
        records = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
