"""Wraps an arbitrary LLM-judge score as a DeferGuard signal.

There is deliberately no algorithm in this module. Per
``docs/choosing_a_confidence_signal.md``, DeferGuard's calibration step
does not care where a signal came from -- a judge score is already a
float, and the *only* things worth doing to it before handing it to
``core.calibrator.Calibrator.decide()`` are (a) validating it's actually
in the range you think it's in, so a malformed judge response fails loudly
here instead of silently corrupting a calibration set, and (b) rescaling
it into DeferGuard's convention (higher = more confident, in `[0, 1]`) if
your judge uses a different scale (e.g. 1-10, or "confident" means low
rather than high).

This class exists for the same reason ``LogprobSignal`` and
``EnsembleVoteSignal`` do: a consistent, discoverable import path, not
because judge scores need special handling core-side.
"""

from __future__ import annotations


class JudgeScoreSignal:
    """Validate and optionally rescale a raw LLM-judge score into a DeferGuard signal."""

    @staticmethod
    def from_raw_score(score: float, *, valid_range: tuple[float, float] = (0.0, 1.0)) -> float:
        """Pass a judge score through unchanged, after checking it's in range.

        Raises ``ValueError`` (not a silent clamp) if the score is outside
        ``valid_range`` -- an out-of-range judge score is far more likely
        to indicate a malformed prompt/response than a value DeferGuard
        should quietly accept.
        """
        lo, hi = valid_range
        if not (lo <= score <= hi):
            raise ValueError(
                f"judge score {score} is outside the expected range [{lo}, {hi}]; "
                "if your judge legitimately scores outside this range, pass the "
                "correct valid_range rather than suppressing this check"
            )
        return float(score)

    @staticmethod
    def from_scaled_score(
        score: float,
        *,
        score_range: tuple[float, float],
        higher_is_more_confident: bool = True,
    ) -> float:
        """Linearly rescale an arbitrary-range judge score into `[0, 1]`.

        ``score_range`` is the judge's own scale, e.g. ``(1, 10)`` for a
        1-10 rubric. Set ``higher_is_more_confident=False`` if your judge's
        scale is inverted (e.g. it scores *risk*, where a lower number is
        better) -- DeferGuard's convention is always higher = more
        confident the action is correct, so this flips the scale for you
        rather than requiring every caller to remember to do it themselves.
        """
        lo, hi = score_range
        if hi <= lo:
            raise ValueError(f"score_range must have hi > lo, got {score_range}")
        if not (lo <= score <= hi):
            raise ValueError(f"score {score} is outside score_range {score_range}")
        normalized = (score - lo) / (hi - lo)
        return normalized if higher_is_more_confident else 1.0 - normalized
