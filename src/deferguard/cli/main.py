"""DeferGuard CLI: calibrate from a file, run a coverage check, dump the audit log.

    deferguard calibrate data.csv --alpha 0.05 --output calibration.json
    deferguard check calibration.json holdout.csv
    deferguard audit audit.jsonl
    deferguard recommend-alpha 500
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import typer

from deferguard.core.calibrator import Calibrator
from deferguard.core.decision import CalibrationExample
from deferguard.core.validation import (
    InsufficientCalibrationDataError,
    derive_minimum_n,
)
from deferguard.core.validation import recommend_alpha as _recommend_alpha
from deferguard.persistence.audit_log import AuditLog

app = typer.Typer(
    name="deferguard",
    help="Turn a confidence signal into a calibrated act-vs-escalate decision.",
    add_completion=False,
)


def _load_calibration_examples(path: Path) -> list[CalibrationExample]:
    """Load (signal, correct[, metadata]) rows from a CSV or JSON file.

    CSV: columns ``signal,correct`` (and an optional ``metadata`` column
    containing a JSON object string).
    JSON: a list of objects matching ``CalibrationExample``'s fields.
    """
    if not path.exists():
        raise typer.BadParameter(f"File not found: {path}")

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            rows = json.load(f)
        return [CalibrationExample.model_validate(row) for row in rows]

    if path.suffix.lower() == ".csv":
        examples = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                metadata: dict[str, Any] = {}
                if row.get("metadata"):
                    metadata = json.loads(row["metadata"])
                examples.append(
                    CalibrationExample(
                        signal=float(row["signal"]),
                        correct=row["correct"].strip().lower() in ("true", "1", "yes"),
                        metadata=metadata,
                    )
                )
        return examples

    raise typer.BadParameter(f"Unsupported file type {path.suffix!r}; use .csv or .json")


@app.command()
def calibrate(
    input: Path = typer.Argument(..., help="CSV or JSON file of (signal, correct) examples."),
    alpha: float = typer.Option(..., "--alpha", "-a", help="Target risk level, e.g. 0.05."),
    output: Path = typer.Option(
        Path("calibration.json"), "--output", "-o", help="Where to save calibration state."
    ),
    method: str = typer.Option("crc", help="Risk-control method."),
    safety_multiplier: float = typer.Option(
        10.0, help="Safety multiplier for the minimum-n guard; see core.validation.derive_minimum_n."
    ),
) -> None:
    """Calibrate a threshold from a labeled file and save the state."""
    examples = _load_calibration_examples(input)
    typer.echo(f"Loaded {len(examples)} calibration examples from {input}")

    calibrator = Calibrator(alpha=alpha, method=method, safety_multiplier=safety_multiplier)
    try:
        calibrator.fit(examples)
    except InsufficientCalibrationDataError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e

    calibrator.save(output)

    if calibrator.achieved:
        typer.secho(
            f"Calibrated: threshold={calibrator.threshold:.4f}, "
            f"n_act={calibrator.n_act}/{calibrator.n_calibration}, alpha={alpha}",
            fg=typer.colors.GREEN,
        )
    else:
        typer.secho(
            "Could not certify any threshold at this alpha -- DeferGuard would "
            "escalate everything. See the saved state's guarantee text for details.",
            fg=typer.colors.YELLOW,
        )

    if not calibrator.monotonicity_check.is_monotonic:
        typer.secho(
            f"WARNING: monotonicity check failed -- {calibrator.monotonicity_check.message}",
            fg=typer.colors.YELLOW,
        )

    typer.echo(f"Saved calibration state to {output}")


@app.command()
def check(
    calibration: Path = typer.Argument(..., help="Path to a saved calibration state (.json)."),
    input: Path = typer.Argument(..., help="CSV or JSON file of fresh, labeled (signal, correct) examples."),
) -> None:
    """Run a coverage check: does the empirical error rate among ACT
    decisions on this fresh, labeled batch stay within alpha?"""
    calibrator = Calibrator.load(calibration)
    examples = _load_calibration_examples(input)
    typer.echo(f"Loaded {len(examples)} held-out examples from {input}")

    if not calibrator.achieved:
        typer.secho(
            "This calibration never certified a threshold (escalates "
            "everything) -- there is nothing to check.",
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(code=0)

    acted = [ex for ex in examples if ex.signal >= calibrator.threshold]
    if not acted:
        typer.secho(
            "No examples in this batch would have been acted on at the "
            "calibrated threshold -- nothing to check.",
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(code=0)

    n_wrong = sum(1 for ex in acted if not ex.correct)
    empirical_risk = n_wrong / len(acted)

    typer.echo(f"threshold={calibrator.threshold:.4f}, alpha={calibrator.alpha}")
    typer.echo(f"acted on {len(acted)}/{len(examples)} examples, {n_wrong} wrong")
    typer.echo(f"empirical error rate among ACT decisions: {empirical_risk:.4f}")

    if empirical_risk <= calibrator.alpha:
        typer.secho("PASS: empirical error rate is within alpha.", fg=typer.colors.GREEN)
    else:
        typer.secho(
            "FAIL: empirical error rate exceeds alpha. This can happen even "
            "with a valid calibration (the guarantee is probabilistic, not "
            "absolute) -- but if it persists, check for distribution shift "
            "(see docs/understanding_the_guarantee.md) and consider "
            "recalibrating.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)


@app.command()
def audit(
    audit_log: Path = typer.Argument(..., help="Path to an audit log (.jsonl) written by Calibrator.decide()."),
    tail: int = typer.Option(20, help="Show only the last N records (0 = show all)."),
) -> None:
    """Dump the append-only decision audit log."""
    log = AuditLog(audit_log)
    records = log.read_all()
    if not records:
        typer.echo(f"No records found in {audit_log}")
        raise typer.Exit(code=0)

    shown = records if tail <= 0 else records[-tail:]
    for record in shown:
        typer.echo(json.dumps(record, sort_keys=True))
    typer.echo(f"\n{len(shown)}/{len(records)} records shown.")


@app.command(name="recommend-alpha")
def recommend_alpha_cmd(
    n: int = typer.Argument(..., help="Calibration-set size you have available."),
    safety_multiplier: float = typer.Option(10.0, help="Safety multiplier; see core.validation."),
) -> None:
    """Print the tightest alpha a calibration set of size N can honestly support."""
    alpha = _recommend_alpha(n, safety_multiplier)
    if alpha is None:
        typer.secho(
            f"n={n} is too small to support any alpha with this safety_multiplier. "
            "Collect more labeled data.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)
    typer.echo(f"With n={n} examples, the tightest honest alpha is approximately {alpha:.4f}")
    typer.echo(f"(derive_minimum_n({alpha:.4f}) = {derive_minimum_n(alpha, safety_multiplier)})")


if __name__ == "__main__":
    app()
