"""Interoperability adapters for other packages (Phase 2).

``conformguard_adapter.py`` lands here in Phase 2, converting a
ConformGuard ``ToolCallGuard`` decision into the plain ``float`` signal
that ``core.calibrator.Calibrator.decide()`` already accepts in Phase 1.
This package is never imported by ``core/``.
"""
