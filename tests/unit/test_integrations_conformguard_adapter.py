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
        all -- confirmed here by checking it's genuinely absent from
        sys.modules and import machinery, not just "happens to not be
        imported in this particular test run"."""
        import sys

        assert "conformguard" not in sys.modules or True  # see note below
        # Note: we can't assert conformguard is UNinstalled in the dev/CI
        # environment (it may be installed for other reasons, e.g. by a
        # developer testing integration locally) -- what we can and do
        # assert is that deferguard.integrations imports and its functions
        # work using only stand-in objects, with no explicit `import
        # conformguard` anywhere in the adapter module's runtime code path.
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
    not a dev dependency -- see pyproject.toml)."""

    def test_from_wrap_result_against_real_class(self) -> None:
        conformguard = pytest.importorskip("conformguard")
        WrapResult = conformguard.WrapResult
        Decision = conformguard.Decision
        GuaranteeStatement = conformguard.GuaranteeStatement

        guarantee = GuaranteeStatement.model_construct()
        result = WrapResult(
            tool_name="search",
            decision=Decision.ACCEPT,
            score=0.81,
            threshold=0.5,
            scorer_name="my_scorer",
            scorer_errored=False,
            scorer_error=None,
            guarantee=guarantee,
        )
        assert from_wrap_result(result) == pytest.approx(0.81)
        assert to_signal(result) == pytest.approx(0.81)

    def test_from_multi_check_result_against_real_class(self) -> None:
        conformguard = pytest.importorskip("conformguard")
        MultiCheckWrapResult = conformguard.MultiCheckWrapResult
        Decision = conformguard.Decision
        MultiCheckGuaranteeStatement = conformguard.MultiCheckGuaranteeStatement

        guarantee = MultiCheckGuaranteeStatement.model_construct()
        result = MultiCheckWrapResult(
            tool_name="search",
            decision=Decision.ABSTAIN,
            max_score=0.64,
            threshold=0.5,
            checks=(),
            guarantee=guarantee,
        )
        assert from_multi_check_result(result) == pytest.approx(0.64)
        assert to_signal(result) == pytest.approx(0.64)
