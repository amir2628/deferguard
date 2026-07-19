# Contributing to DeferGuard

## Setup

```bash
git clone <repo>
cd deferguard
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Test tiers

```bash
pytest tests/unit tests/property                # fast, no network -- run on every commit
pytest tests/coverage_validation/synthetic       # the coverage-guarantee proof; required
                                                  # before merging any change to
                                                  # core/risk_control.py or core/validation.py
pytest tests/coverage_validation/live -m live    # opt-in, requires a real API key; not
                                                  # required for every PR
pytest tests/integration                         # CLI end-to-end
```

Run the full fast suite plus the coverage-validation suite before opening a PR:

```bash
pytest tests/unit tests/property tests/coverage_validation/synthetic tests/integration
```

## The one rule that matters most here

**This project's credibility is the coverage-validation suite, not the code.** A
calibration tool with unvalidated coverage is worse than no tool at all — it creates
false confidence. Any change to `core/risk_control.py` (the threshold-selection
algorithm) or `core/validation.py` (the minimum-n derivation, the monotonicity check)
must be re-validated against `tests/coverage_validation/synthetic/` before merging,
and the README's coverage table must be regenerated from a real run, not hand-edited.

If you're tempted to tweak the algorithm and the existing tests still pass: that's not
sufficient. Run the coverage-validation suite and look at the actual numbers. This
project caught a real, silent under-coverage bug this way during Phase 1 development
(see `docs/architecture.md`) — the unit tests alone did not catch it.

## Design decisions you should know before changing core/

- `core/` has zero dependency on `signals/`, `integrations/`, or `telemetry/` in
  either direction. `Calibrator` only ever consumes a bare `float`. Don't couple the
  core API to any specific signal-extraction mechanism.
- `Calibrator.recalibrate()` must remain a pure function of `(signal, correct)` pairs
  alone — no hidden state, no dependency on how the signal was produced. There's a
  unit test (`tests/unit/test_calibrator.py::TestRecalibrate::
  test_recalibrate_requires_only_bare_floats_and_booleans`) that constructs its input
  from bare floats/bools with zero imports from any signal-producing module, as a
  concrete, checkable form of this guarantee.
- If a design decision turns out to be wrong once you've written real code against it
  (a different finite-sample correction is needed, a minimum-n formula is too
  conservative or too lenient in practice), **flag it and fix it, documented, with the
  reasoning preserved** — don't silently diverge from what the docs claim. See
  `core/risk_control.py`'s module docstring for what this looks like in practice.

## Style

- No comments that restate what the code does; comments should explain *why*, not
  *what*, especially for anything involving the statistical derivations.
- Prefer small, well-tested functions over clever one-liners in the statistical core
  — this code needs to be auditable by someone who doesn't trust it yet.

## Reporting issues

Open an issue with a minimal reproduction. For anything touching the coverage
guarantee itself, include the calibration set size, `alpha`, and (if possible) the
signal-generating process, so the report can be turned into a coverage-validation test
case.
