"""Interoperability adapters for other packages (Phase 2).

``conformguard_adapter.py`` converts a ConformGuard decision object
(``WrapResult`` or ``MultiCheckWrapResult`` -- see that module's docstring
for why it's not called ``ToolCallGuard``, which doesn't exist in the real
package) into the plain ``float`` signal that
``core.calibrator.Calibrator.decide()`` already accepted since Phase 1.
This package is never imported by ``core/``, and this module itself has no
runtime dependency on ``conformguard`` (duck-typed; see that module's
docstring).
"""

from deferguard.integrations.conformguard_adapter import (
    from_multi_check_result,
    from_wrap_result,
    to_signal,
)

__all__ = ["to_signal", "from_wrap_result", "from_multi_check_result"]
