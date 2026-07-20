#!/usr/bin/env python3
"""Re-verify that Phase 3's cost-aware refactor of ``core/risk_control.py``
did not change ``ConformalRiskControl.select_threshold``'s pre-Phase-3
(budget-less) behavior.

Why this script exists
-----------------------
Phase 3 (commit range starting at ``a13a919``, "Phase 3: multi-expert
routing + conditional coverage") refactored ``ConformalRiskControl`` to
add cost-aware calibration (``max_escalation_rate``), moving the original
grid-search body into a private ``_search`` helper. Before reusing
``qwen2.5:7b``/``gemma3:4b``'s real, already-persisted hard-benchmark data
(see ``docs/phase3_real_world_validation.md``) for the ``GroupCalibrator``
and cost-aware real-model validation, this refactor was checked for a
regression by running both the pre-Phase-3 and post-Phase-3
``select_threshold`` against that same real data and confirming identical
output. That check was done as a one-off interactive comparison and never
captured as a runnable artifact -- this script is that artifact, so the
claim stays independently re-verifiable rather than becoming a trust-me
assertion once the pre-Phase-3 code is only reachable through git log
archaeology.

What it checks
---------------
1. **Always runs, no external data required**: loads the pre-Phase-3
   ``ConformalRiskControl`` implementation directly from git history at
   ``PRE_PHASE3_COMMIT`` (the last commit before Phase 3 touched this
   file) via ``git show``, and compares it against the current
   implementation on the exact hand-computed 20-example fixture already
   used in ``tests/unit/test_risk_control.py`` (``SIGNALS``/``CORRECT``),
   across the same alpha values that fixture's tests exercise.
2. **Best-effort, if present**: if any real per-question live-run JSON
   files exist under ``tests/coverage_validation/live/results/*_hard.json``
   (git-ignored, regenerable -- see that directory's convention), also
   compares old vs. new on each one found. This reproduces the exact
   check originally run against ``qwen2.5:7b``/``gemma3:4b``'s real data,
   but degrades gracefully (skips with a note, does not fail) when no
   such files are present, e.g. on a fresh clone or CI.

For every case, both implementations are called with
``max_escalation_rate=None`` (the pre-Phase-3 call shape) at a small
alpha sweep, and ``achieved``/``threshold``/``n_act``/``corrected_risk``
are compared exactly.

Usage
-----
    python scripts/verify_phase3_risk_control_no_regression.py

Exits 0 and prints "ALL CHECKS PASSED" if every comparison matches; exits
1 and prints the first mismatch otherwise.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRE_PHASE3_COMMIT = "6e9ced3"  # last commit before Phase 3 touched risk_control.py
RISK_CONTROL_PATH = "src/deferguard/core/risk_control.py"

ALPHA_SWEEP = [0.4, 0.3, 0.25, 0.2, 0.1]


def _load_pre_phase3_module():
    """Load the pre-Phase-3 risk_control.py straight from git history."""
    source = subprocess.run(
        ["git", "show", f"{PRE_PHASE3_COMMIT}:{RISK_CONTROL_PATH}"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout

    tmp_path = REPO_ROOT / "scripts" / "_pre_phase3_risk_control_tmp.py"
    tmp_path.write_text(source)
    try:
        spec = importlib.util.spec_from_file_location("pre_phase3_risk_control", tmp_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["pre_phase3_risk_control"] = module  # required: dataclass() needs
        # the defining module registered in sys.modules to resolve type hints
        spec.loader.exec_module(module)
        return module
    finally:
        tmp_path.unlink()


def _compare(old_mod, new_mod, signals, losses, label: str) -> list[str]:
    import numpy as np

    signals = np.asarray(signals, dtype=float)
    losses = np.asarray(losses, dtype=float)
    mismatches = []
    for alpha in ALPHA_SWEEP:
        old = old_mod.ConformalRiskControl().select_threshold(signals, losses, alpha, min_n_act=1)
        new = new_mod.ConformalRiskControl().select_threshold(signals, losses, alpha, min_n_act=1)

        same = (
            old.achieved == new.achieved
            and (old.threshold == new.threshold or (math.isnan(old.threshold) and math.isnan(new.threshold))
                 or (math.isinf(old.threshold) and math.isinf(new.threshold)))
            and old.n_act == new.n_act
            and (
                (math.isnan(old.corrected_risk) and math.isnan(new.corrected_risk))
                or math.isclose(old.corrected_risk, new.corrected_risk, rel_tol=1e-9, abs_tol=1e-12)
            )
        )
        status = "OK" if same else "MISMATCH"
        print(
            f"  [{label} alpha={alpha}] {status}  "
            f"old(achieved={old.achieved}, threshold={old.threshold}, n_act={old.n_act}, corrected_risk={old.corrected_risk})  "
            f"new(achieved={new.achieved}, threshold={new.threshold}, n_act={new.n_act}, corrected_risk={new.corrected_risk})"
        )
        if not same:
            mismatches.append(f"{label} alpha={alpha}")
    return mismatches


def main() -> int:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from deferguard.core import risk_control as new_mod

    old_mod = _load_pre_phase3_module()

    all_mismatches = []

    # 1. Always-available fixture (from tests/unit/test_risk_control.py).
    sys.path.insert(0, str(REPO_ROOT / "tests" / "unit"))
    import test_risk_control as fixture  # noqa: E402

    print("=== Fixed 20-example hand-computed fixture (always available) ===")
    all_mismatches += _compare(old_mod, new_mod, fixture.SIGNALS, fixture.LOSSES, "fixture")

    # 2. Best-effort: any real persisted live-run data, if present locally.
    results_dir = REPO_ROOT / "tests" / "coverage_validation" / "live" / "results"
    hard_files = sorted(results_dir.glob("*_hard.json")) if results_dir.is_dir() else []
    if not hard_files:
        print("\n=== No live-run JSON files found under "
              f"{results_dir.relative_to(REPO_ROOT)} -- skipping real-data comparison "
              "(these are git-ignored and regenerable; re-run the live tests to produce "
              "them if you want this part exercised) ===")
    else:
        print(f"\n=== {len(hard_files)} real live-run file(s) found -- comparing on real data ===")
        for path in hard_files:
            data = json.loads(path.read_text())
            signals = [r["signal"] for r in data["records"]]
            correct = [r["correct_strict"] for r in data["records"]]
            losses = [0.0 if c else 1.0 for c in correct]
            all_mismatches += _compare(old_mod, new_mod, signals, losses, data["model"])

    if all_mismatches:
        print(f"\nFAILED: {len(all_mismatches)} mismatch(es): {all_mismatches}")
        return 1
    print("\nALL CHECKS PASSED: current select_threshold is behavior-identical to "
          f"pre-Phase-3 ({PRE_PHASE3_COMMIT}) for max_escalation_rate=None.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
