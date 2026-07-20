"""Routing to a specific expert/queue among multiple, given an escalation
has already been decided (see ``routing.segregativity`` for the current,
and so far only, mechanism). Deliberately a separate top-level package
from ``core`` -- see ``routing.segregativity``'s module docstring for why
this composes with, but does not modify, ``core.calibrator.Calibrator``.
"""

from deferguard.routing.segregativity import (
    ExpertAssessment,
    RoutingResult,
    SegregativityRouter,
)

__all__ = ["ExpertAssessment", "RoutingResult", "SegregativityRouter"]
