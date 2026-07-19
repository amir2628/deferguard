"""Integration tests for the deferguard CLI (spec section 6/8: calibrate from
a CSV/JSON file, run a coverage check, dump the audit log)."""

from __future__ import annotations

import csv
import json

import numpy as np
from typer.testing import CliRunner

from deferguard.cli.main import app
from deferguard.core.calibrator import Calibrator
from deferguard.core.decision import CalibrationExample

runner = CliRunner()


def _write_csv(path, n, seed, sharpness=4.0):
    rng = np.random.default_rng(seed)
    signal = rng.uniform(0.0, 1.0, n)
    true_prob = 1.0 - (1.0 - signal) ** sharpness
    correct = rng.uniform(0.0, 1.0, n) < true_prob
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["signal", "correct"])
        for s, c in zip(signal, correct):
            writer.writerow([s, c])


def _write_json(path, n, seed, sharpness=4.0):
    rng = np.random.default_rng(seed)
    signal = rng.uniform(0.0, 1.0, n)
    true_prob = 1.0 - (1.0 - signal) ** sharpness
    correct = rng.uniform(0.0, 1.0, n) < true_prob
    rows = [{"signal": float(s), "correct": bool(c)} for s, c in zip(signal, correct)]
    path.write_text(json.dumps(rows))


class TestCalibrateCommand:
    def test_calibrate_from_csv(self, tmp_path) -> None:
        csv_path = tmp_path / "cal.csv"
        _write_csv(csv_path, 1000, seed=0)
        output = tmp_path / "calibration.json"

        result = runner.invoke(
            app, ["calibrate", str(csv_path), "--alpha", "0.1", "--output", str(output)]
        )
        assert result.exit_code == 0, result.output
        assert output.exists()
        assert "Calibrated" in result.output or "Could not certify" in result.output

    def test_calibrate_from_json(self, tmp_path) -> None:
        json_path = tmp_path / "cal.json"
        _write_json(json_path, 1000, seed=0)
        output = tmp_path / "calibration.json"

        result = runner.invoke(
            app, ["calibrate", str(json_path), "--alpha", "0.1", "--output", str(output)]
        )
        assert result.exit_code == 0, result.output
        assert output.exists()

        state = json.loads(output.read_text())
        assert state["alpha"] == 0.1
        assert state["n_calibration"] == 1000

    def test_calibrate_insufficient_data_exits_nonzero(self, tmp_path) -> None:
        csv_path = tmp_path / "cal.csv"
        _write_csv(csv_path, 20, seed=0)
        output = tmp_path / "calibration.json"

        result = runner.invoke(
            app, ["calibrate", str(csv_path), "--alpha", "0.01", "--output", str(output)]
        )
        assert result.exit_code == 1
        assert "requires" in result.output

    def test_calibrate_missing_file(self, tmp_path) -> None:
        result = runner.invoke(
            app,
            ["calibrate", str(tmp_path / "nope.csv"), "--alpha", "0.1"],
        )
        assert result.exit_code != 0

    def test_calibrate_unsupported_extension(self, tmp_path) -> None:
        bad_path = tmp_path / "cal.txt"
        bad_path.write_text("signal,correct\n0.5,true\n")
        result = runner.invoke(app, ["calibrate", str(bad_path), "--alpha", "0.1"])
        assert result.exit_code != 0


class TestCheckCommand:
    def test_check_passes_on_matching_distribution(self, tmp_path) -> None:
        cal_csv = tmp_path / "cal.csv"
        _write_csv(cal_csv, 1500, seed=0)
        calibration_path = tmp_path / "calibration.json"
        runner.invoke(
            app,
            ["calibrate", str(cal_csv), "--alpha", "0.1", "--output", str(calibration_path)],
        )

        holdout_csv = tmp_path / "holdout.csv"
        _write_csv(holdout_csv, 500, seed=1)

        result = runner.invoke(app, ["check", str(calibration_path), str(holdout_csv)])
        assert result.exit_code == 0, result.output
        assert "empirical error rate" in result.output

    def test_check_reports_failure_on_shifted_distribution(self, tmp_path) -> None:
        cal_csv = tmp_path / "cal.csv"
        _write_csv(cal_csv, 1500, seed=0, sharpness=4.0)
        calibration_path = tmp_path / "calibration.json"
        runner.invoke(
            app,
            ["calibrate", str(cal_csv), "--alpha", "0.1", "--output", str(calibration_path)],
        )

        # Shifted holdout: much weaker signal-correctness relationship.
        rng = np.random.default_rng(2)
        n = 2000
        signal = rng.uniform(0.0, 1.0, n)
        correct = rng.uniform(0.0, 1.0, n) < signal * 0.5
        holdout_csv = tmp_path / "holdout_shifted.csv"
        with holdout_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["signal", "correct"])
            for s, c in zip(signal, correct):
                writer.writerow([s, c])

        result = runner.invoke(app, ["check", str(calibration_path), str(holdout_csv)])
        assert result.exit_code == 1
        assert "FAIL" in result.output


class TestAuditCommand:
    def test_audit_dumps_records(self, tmp_path) -> None:
        audit_path = tmp_path / "audit.jsonl"
        rng = np.random.default_rng(0)
        n = 1000
        signal = rng.uniform(0.0, 1.0, n)
        true_prob = 1.0 - (1.0 - signal) ** 4.0
        correct = rng.uniform(0.0, 1.0, n) < true_prob
        examples = [
            CalibrationExample(signal=float(s), correct=bool(c))
            for s, c in zip(signal, correct)
        ]
        calibrator = Calibrator(alpha=0.1, audit_log_path=audit_path)
        calibrator.fit(examples)
        calibrator.decide(signal=0.9)
        calibrator.decide(signal=0.1)

        result = runner.invoke(app, ["audit", str(audit_path)])
        assert result.exit_code == 0, result.output
        assert "2/2 records shown" in result.output

    def test_audit_missing_log_reports_empty(self, tmp_path) -> None:
        result = runner.invoke(app, ["audit", str(tmp_path / "nope.jsonl")])
        assert result.exit_code == 0
        assert "No records found" in result.output

    def test_audit_tail_limits_output(self, tmp_path) -> None:
        audit_path = tmp_path / "audit.jsonl"
        rng = np.random.default_rng(0)
        n = 1000
        signal = rng.uniform(0.0, 1.0, n)
        true_prob = 1.0 - (1.0 - signal) ** 4.0
        correct = rng.uniform(0.0, 1.0, n) < true_prob
        examples = [
            CalibrationExample(signal=float(s), correct=bool(c))
            for s, c in zip(signal, correct)
        ]
        calibrator = Calibrator(alpha=0.1, audit_log_path=audit_path)
        calibrator.fit(examples)
        for s in [0.9, 0.8, 0.7, 0.6, 0.5]:
            calibrator.decide(signal=s)

        result = runner.invoke(app, ["audit", str(audit_path), "--tail", "2"])
        assert result.exit_code == 0
        assert "2/5 records shown" in result.output


class TestRecommendAlphaCommand:
    def test_recommend_alpha_prints_value(self) -> None:
        result = runner.invoke(app, ["recommend-alpha", "500"])
        assert result.exit_code == 0
        assert "tightest honest alpha" in result.output

    def test_recommend_alpha_too_small_n(self) -> None:
        result = runner.invoke(app, ["recommend-alpha", "1"])
        assert result.exit_code == 1
