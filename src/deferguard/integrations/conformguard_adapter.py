"""Thin adapter: convert a ConformGuard decision object into the plain
float DeferGuard's core already accepts.

Verified against the real public ``conformguard`` package (PyPI:
https://pypi.org/project/conformguard/, source:
https://github.com/amir2628/conformguard) by reading its actual source,
not assumed from this project's own earlier build notes -- see
docs/architecture.md for why guessing at a dependency's shape is exactly
the kind of mistake this project has committed to catching before it
ships. Two things worth flagging about what was actually found there,
since it differs from what this project's Phase 1 stub anticipated:

1. There is no class named ``ToolCallGuard`` in the real package. The
   decision object returned by ``conformguard.wrap()`` is
   ``conformguard.WrapResult``; the joint multi-check variant returned by
   ``conformguard.decide_multi_check()`` is
   ``conformguard.MultiCheckWrapResult``. This module adapts both.
2. ``WrapResult`` *does* carry a numeric ``score: float`` field (confirmed
   by reading ``src/conformguard/core/decision.py``, not just the README,
   since an earlier, README-only pass genuinely suggested there might be
   no numeric field at all -- "decisions use categorical accept/abstain")
   alongside the categorical ``decision`` (accept/abstain). So the seam
   reserved in Phase 1 (``decide(signal=tool_call_guard_result.score)``)
   is realizable almost exactly as sketched, just against
   ``WrapResult.score`` rather than a ``ToolCallGuard.score`` that
   doesn't exist. ``MultiCheckWrapResult`` has no single ``score`` field;
   its joint decision is keyed on ``max_score`` (the max-nonconformity
   reduction across all K checks, per ConformGuard's PASC multi-check
   design), which this module uses as the multi-check equivalent.

Verified field shapes (as of the versions read):

    class WrapResult(BaseModel):
        tool_name: str
        decision: Decision            # Decision.ACCEPT | Decision.ABSTAIN
        score: float
        threshold: float
        scorer_name: str
        scorer_errored: bool
        scorer_error: str | None
        guarantee: GuaranteeStatement

    class MultiCheckWrapResult(BaseModel):
        tool_name: str
        decision: Decision
        max_score: float
        threshold: float
        checks: tuple[CheckResult, ...]
        guarantee: MultiCheckGuaranteeStatement

3. Actually *calling* a function wrapped with ``conformguard.wrap()`` (as
   opposed to previewing a decision) returns ``conformguard.WrapCallResult``,
   not ``WrapResult`` -- confirmed by round-tripping a real ``wrap()`` call
   against the installed package (``pip install conformguard``), not just
   reading source. ``WrapCallResult`` is **not** a subclass of ``WrapResult``
   (``issubclass(WrapCallResult, WrapResult)`` is ``False`` -- both simply
   inherit from ``pydantic.BaseModel`` independently); it has the same
   ``score``/``threshold``/... fields plus an ``output`` field for the
   wrapped function's return value. A strict ``isinstance(result,
   WrapResult)`` check -- the more obvious-looking implementation -- would
   therefore have silently rejected every real ``WrapCallResult`` this
   adapter is actually going to see in practice. This is exactly why
   ``to_signal`` dispatches on attribute presence (``hasattr``) rather than
   type, and it is the kind of gap that only shows up by actually running
   the real dependency, not by reading its source in isolation.

Deliberately duck-typed, not import-coupled
----------------------------------------------
This module does NOT import ``conformguard`` at runtime -- only under
``TYPE_CHECKING``, for static type hints. The conversion functions below
only need ``.score`` or ``.max_score`` to be present on whatever object is
passed in, which means: (a) this module -- and DeferGuard's install as a
whole -- has no hard runtime dependency on the ``conformguard`` package
itself (installing plain ``deferguard`` still pulls zero ML-stack and zero
ConformGuard dependencies, preserving the Phase 1 boundary), and (b) the
adapter keeps working even if a future ConformGuard release restructures
its class hierarchy without renaming these two fields. ``core/`` never
imports this module or ``conformguard`` -- this is a one-directional
converter, per the architecture boundary established in Phase 1
(``core.calibrator.Calibrator.decide()`` only ever accepts a bare
``float``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from conformguard import MultiCheckWrapResult, WrapResult


def from_wrap_result(result: "WrapResult") -> float:
    """Extract the plain float signal from a single-check ConformGuard decision.

    ``WrapResult.score`` is the raw scorer output ConformGuard calibrated
    its own accept/abstain threshold against -- exactly the kind of signal
    DeferGuard's own, independent calibration is designed to consume. Feed
    it through ``core.validation.check_monotonicity`` (run automatically
    by ``Calibrator.fit()``) to see whether this particular scorer is
    actually informative for your data before trusting a threshold built
    on it.
    """
    return float(result.score)


def from_multi_check_result(result: "MultiCheckWrapResult") -> float:
    """Extract the plain float signal from a joint, multi-check ConformGuard decision.

    Uses ``max_score`` -- the joint max-nonconformity reduction across all
    K checks that ConformGuard's own multi-check (PASC) calibration
    thresholds against.
    """
    return float(result.max_score)


def to_signal(result: Any) -> float:
    """Convert either ConformGuard decision type into a DeferGuard signal.

    Dispatches on the presence of ``max_score`` vs ``score`` (checked in
    that order, since ``MultiCheckWrapResult`` has no ``score`` field to
    collide with) rather than a strict ``isinstance`` check against
    ``conformguard`` classes, matching this module's duck-typed, import-free
    design.
    """
    if hasattr(result, "max_score"):
        return from_multi_check_result(result)
    if hasattr(result, "score"):
        return from_wrap_result(result)
    raise TypeError(
        f"Don't know how to extract a signal from {type(result).__name__!r} -- "
        "expected a conformguard.WrapResult (with .score) or "
        "conformguard.MultiCheckWrapResult (with .max_score)."
    )
