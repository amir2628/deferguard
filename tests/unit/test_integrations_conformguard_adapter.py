"""Unit tests for integrations.conformguard_adapter.

No independent oracle needed for the core extraction functions
(``from_wrap_result``, ``from_multi_check_result``): they perform no
computation, only attribute access (``result.score`` /
``result.max_score``). The "expected value" in each test is simply
whatever value the test itself assigned to that attribute when
constructing the stand-in object -- there is no algorithm here whose bug
a matching oracle could replicate, only a question of "does this read the
correctly-named field", which a direct equality check against a
self-chosen value answers completely.

Stand-in objects (``SimpleNamespace``) are used instead of real
``conformguard`` classes so these tests run without the optional
``conformguard`` dependency installed -- matching this module's own
duck-typed, import-free design (see conformguard_adapter.py's module
docstring). ``TestAgainstRealConformGuard`` below additionally exercises
the real package when it happens to be installed (skipped otherwise),
since a stand-in object can only prove the extraction logic is right
given the field names *I* chose to test against -- it can't independently
prove those are the field names the real package actually uses. That
verification was already done live during development (see
conformguard_adapter.py's module docstring point 3: ``WrapCallResult`` is
not a subclass of ``WrapResult``, discovered exactly this way) -- this
class makes it a repeatable, checked-in test rather than a one-off.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from deferguard.integrations import from_multi_check_result, from_wrap_result, to_signal


class TestFromWrapResult:
    def test_extracts_score_field(self) -> None:
        result = SimpleNamespace(tool_name="search", decision="accept", score=0.73, threshold=0.5)
        assert from_wrap_result(result) == pytest.approx(0.73)

    def test_returns_plain_float_not_numpy_or_decimal(self) -> None:
        result = SimpleNamespace(score=0.5)
        signal = from_wrap_result(result)
        assert type(signal) is float


class TestFromMultiCheckResult:
    def test_extracts_max_score_field(self) -> None:
        result = SimpleNamespace(
            tool_name="search", decision="accept", max_score=0.42, threshold=0.5, checks=()
        )
        assert from_multi_check_result(result) == pytest.approx(0.42)

    def test_returns_plain_float(self) -> None:
        result = SimpleNamespace(max_score=0.1)
        assert type(from_multi_check_result(result)) is float


class TestToSignalDispatch:
    def test_dispatches_single_check_via_score(self) -> None:
        result = SimpleNamespace(score=0.9, threshold=0.5)
        assert to_signal(result) == pytest.approx(0.9)

    def test_dispatches_multi_check_via_max_score(self) -> None:
        result = SimpleNamespace(max_score=0.3, threshold=0.5)
        assert to_signal(result) == pytest.approx(0.3)

    def test_prefers_max_score_when_both_present(self) -> None:
        # Documents the dispatch order explicitly (see to_signal's
        # docstring): if an object somehow has both fields, max_score wins.
        result = SimpleNamespace(score=0.9, max_score=0.1)
        assert to_signal(result) == pytest.approx(0.1)

    def test_unrecognized_shape_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="Don't know how to extract"):
            to_signal(SimpleNamespace(foo="bar"))

    def test_error_message_names_the_actual_type(self) -> None:
        class Bogus:
            pass

        with pytest.raises(TypeError, match="Bogus"):
            to_signal(Bogus())


class TestNoRuntimeConformguardDependency:
    def test_module_does_not_import_conformguard_at_runtime(self) -> None:
        """Regression test for the design decision documented in
        conformguard_adapter.py: this module must import fine (and its
        functions must work) with no 'conformguard' package installed at
        all. We deliberately do NOT assert 'conformguard' is absent from
        sys.modules -- it may legitimately be installed for other reasons
        in a dev/CI environment (e.g. a developer testing integration
        locally, or another test module importing it), and that has no
        bearing on whether *this* module has a hard runtime dependency on
        it. What we can and do assert is static: there is no unguarded,
        always-executed `import conformguard` anywhere in the adapter
        module's own source."""
        import inspect

        import deferguard.integrations.conformguard_adapter as mod

        source = inspect.getsource(mod)
        # The only mention of "conformguard" as an import should be inside
        # the `if TYPE_CHECKING:` guard, never at module level otherwise.
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith("from conformguard") or stripped.startswith("import conformguard"):
                # Must be indented (i.e. inside the TYPE_CHECKING block),
                # not a top-level, always-executed import.
                assert line.startswith(" ") or line.startswith("\t"), (
                    f"found an unguarded top-level conformguard import: {line!r}"
                )


class TestAgainstRealConformGuard:
    """Exercises the real conformguard package's actual classes, skipped
    if it isn't installed (it's an optional extra, deferguard[conformguard],
    not a dev dependency -- see pyproject.toml).

    Both tests below round-trip through conformguard's actual public API
    (calibrate()/wrap() and calibrate_multi_check()/decide_multi_check())
    rather than constructing a WrapResult/MultiCheckWrapResult directly via
    its pydantic constructor. Constructing the model directly only proves
    the adapter reads the field names *I* chose to set -- it says nothing
    about whether those are the field names conformguard's own calibration
    machinery actually populates on an object it produces itself. Both
    functions require at least conformguard's own `hard_minimum_size`
    (100, as of the version this was verified against -- see
    conformguard.core.calibration.calibrate's and
    conformguard.core.multi_check.calibrate_multi_check's default
    `hard_minimum_size` parameter) real calibration examples, so both use
    150 for comfortable margin.
    """

    N_CALIBRATION = 150  # comfortably above conformguard's hard_minimum_size=100

    @staticmethod
    def _calibration_data(conformguard: Any) -> list[tuple[Any, bool]]:
        ToolCallContext = conformguard.ToolCallContext
        return [
            (ToolCallContext(tool_name="search", args={"query": "x" * (i % 40 + 1)}), True)
            for i in range(TestAgainstRealConformGuard.N_CALIBRATION)
        ]

    def test_from_wrap_result_against_real_class(self) -> None:
        conformguard = pytest.importorskip("conformguard")

        def query_length_score(context: Any) -> float:
            return min(len(context.args["query"]) / 50.0, 1.0)

        calibrator = conformguard.calibrate(
            scorer=query_length_score,
            calibration_data=self._calibration_data(conformguard),
            alpha=0.2,
            labeling_source=conformguard.LabelingSource.DETERMINISTIC,
        )

        def search(query: str) -> list[str]:
            return ["result"]

        wrapped_search = conformguard.wrap(
            search,
            calibrator=calibrator,
            on_abstain="escalate",
            context_builder=lambda **kwargs: conformguard.ToolCallContext(
                tool_name="search", args=kwargs
            ),
        )
        result = wrapped_search(query="weather in Berlin and some padding text")

        assert from_wrap_result(result) == pytest.approx(result.score)
        assert to_signal(result) == pytest.approx(result.score)

    def test_from_multi_check_result_against_real_class(self) -> None:
        conformguard = pytest.importorskip("conformguard")
        from conformguard.core.multi_check import calibrate_multi_check, decide_multi_check

        def scorer_a(context: Any) -> float:
            return min(len(context.args.get("query", "")) / 50.0, 1.0)

        def scorer_b(context: Any) -> float:
            return 1.0 if context.args.get("query", "").strip() else 0.0

        calibrator = calibrate_multi_check(
            [scorer_a, scorer_b],
            calibration_data=self._calibration_data(conformguard),
            alpha=0.2,
            labeling_source=conformguard.LabelingSource.DETERMINISTIC,
        )
        context = conformguard.ToolCallContext(
            tool_name="search", args={"query": "weather in Berlin and some padding text"}
        )
        result = decide_multi_check(calibrator, context)

        assert from_multi_check_result(result) == pytest.approx(result.max_score)
        assert to_signal(result) == pytest.approx(result.max_score)
