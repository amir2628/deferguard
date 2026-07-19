"""Unit tests for persistence: state round-trip and audit log."""

from __future__ import annotations

import numpy as np
import pytest

from deferguard import Calibrator, CalibrationExample
from deferguard.persistence.audit_log import AuditLog
from deferguard.persistence.state_store import load_state, save_state


def _make_calibration_set(
    n: int, seed: int = 0, sharpness: float = 4.0
) -> list[CalibrationExample]:
    """Well-separated synthetic signal -- see tests/unit/test_calibrator.py
    for why a raw uninformative Uniform(0,1) signal needs far more data to
    achieve a threshold under the Bonferroni-corrected method."""
    rng = np.random.default_rng(seed)
    signal = rng.uniform(0.0, 1.0, n)
    true_prob = 1.0 - (1.0 - signal) ** sharpness
    correct = rng.uniform(0.0, 1.0, n) < true_prob
    return [
        CalibrationExample(signal=float(s), correct=bool(c))
        for s, c in zip(signal, correct)
    ]


class TestStateStoreRoundTrip:
    def test_save_and_load_state_dict(self, tmp_path) -> None:
        state = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
        path = tmp_path / "state.json"
        save_state(state, path)
        loaded = load_state(path)
        assert loaded == state

    def test_load_missing_file_raises_clear_error(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="No calibration state"):
            load_state(tmp_path / "does_not_exist.json")

    def test_save_creates_parent_directories(self, tmp_path) -> None:
        path = tmp_path / "nested" / "dir" / "state.json"
        save_state({"x": 1}, path)
        assert path.exists()


class TestCalibratorSaveLoadRoundTrip:
    def test_round_trip_identical_threshold_and_metadata(self, tmp_path) -> None:
        calibrator = Calibrator(alpha=0.1)
        calibrator.fit(_make_calibration_set(500))
        path = tmp_path / "calibration.json"
        calibrator.save(path)

        loaded = Calibrator.load(path)
        assert loaded.threshold == calibrator.threshold
        assert loaded.alpha == calibrator.alpha
        assert loaded.n_calibration == calibrator.n_calibration
        assert loaded.achieved == calibrator.achieved
        assert loaded.calibration_hash == calibrator.calibration_hash
        assert loaded.calibrated_at == calibrator.calibrated_at

    def test_loaded_calibrator_can_decide(self, tmp_path) -> None:
        calibrator = Calibrator(alpha=0.1)
        calibrator.fit(_make_calibration_set(500))
        path = tmp_path / "calibration.json"
        calibrator.save(path)

        loaded = Calibrator.load(path)
        decision = loaded.decide(signal=0.9)
        assert decision.action in ("act", "escalate")


class TestAuditLog:
    def test_append_and_read_all(self, tmp_path) -> None:
        calibrator = Calibrator(
            alpha=0.1, audit_log_path=tmp_path / "audit.jsonl"
        )
        calibrator.fit(_make_calibration_set(500))
        calibrator.decide(signal=0.9)
        calibrator.decide(signal=0.1)

        log = AuditLog(tmp_path / "audit.jsonl")
        records = log.read_all()
        assert len(records) == 2
        assert records[0]["signal"] == 0.9
        assert records[1]["signal"] == 0.1
        assert all("decided_at" in r for r in records)

    def test_read_all_on_missing_log_returns_empty(self, tmp_path) -> None:
        log = AuditLog(tmp_path / "does_not_exist.jsonl")
        assert log.read_all() == []

    def test_audit_log_is_append_only_across_instances(self, tmp_path) -> None:
        path = tmp_path / "audit.jsonl"
        AuditLog(path).path.parent.mkdir(parents=True, exist_ok=True)
        calibrator = Calibrator(alpha=0.1, audit_log_path=path)
        calibrator.fit(_make_calibration_set(500))
        calibrator.decide(signal=0.9)

        # A second calibrator instance logging to the same path appends,
        # doesn't overwrite.
        calibrator2 = Calibrator(alpha=0.1, audit_log_path=path)
        calibrator2.fit(_make_calibration_set(500, seed=9))
        calibrator2.decide(signal=0.1)

        records = AuditLog(path).read_all()
        assert len(records) == 2
