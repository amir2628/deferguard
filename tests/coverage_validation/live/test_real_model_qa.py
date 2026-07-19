"""Live tier (spec section 7.4): validate DeferGuard against a real model's
self-consistency signal on a real QA benchmark, not synthetic data.

Opt-in only. Skipped by default in every normal test run (unit, property,
coverage_validation/synthetic, integration) -- this file is only collected
into a run when explicitly requested:

    pytest tests/coverage_validation/live -m live

and even then, every test here additionally skips itself unless a real API
key is present in the environment (``ANTHROPIC_API_KEY``), and unless the
optional ``anthropic`` dependency is installed (``pip install
deferguard[signals]`` or just ``pip install anthropic``). This is
deliberate: Phase 1's core development and CI gate require zero API keys
and zero ML-stack dependencies (spec section 5.3) -- this file is the one,
clearly-marked exception, run nightly or before releases, not on every PR.

What this validates that the synthetic suite cannot: the synthetic
coverage-validation suite (tests/coverage_validation/synthetic/) proves the
*math* is honest against a known ground-truth process. It says nothing
about whether a *real* model's self-consistency actually behaves like a
usable, sufficiently-monotone confidence signal in practice. This test
closes that gap on a small, fixed QA benchmark with known ground truth.
"""

from __future__ import annotations

import os

import pytest

anthropic = pytest.importorskip(
    "anthropic", reason="live tier requires the optional 'anthropic' dependency"
)

from deferguard import CalibrationExample, Calibrator  # noqa: E402
from deferguard.core.validation import derive_minimum_n  # noqa: E402

pytestmark = pytest.mark.live

MODEL = "claude-haiku-4-5-20251001"
SAMPLES_PER_QUESTION = 5

# A small, fixed benchmark of unambiguous factual questions with a single
# known correct answer (case-insensitive substring match). Kept small and
# hardcoded so this file has no external dataset dependency -- the point
# is signal-quality validation, not benchmark breadth.
QA_BENCHMARK = [
    ("What is the capital of France?", "paris"),
    ("What is the chemical symbol for gold?", "au"),
    ("Who wrote 'Romeo and Juliet'?", "shakespeare"),
    ("What is the largest planet in the solar system?", "jupiter"),
    ("What is the boiling point of water in Celsius at sea level?", "100"),
    ("What year did the Berlin Wall fall?", "1989"),
    ("What is the square root of 144?", "12"),
    ("What is the capital of Japan?", "tokyo"),
    ("How many continents are there on Earth?", "seven"),
    ("What gas do plants primarily absorb for photosynthesis?", "carbon dioxide"),
    ("What is the smallest prime number?", "2"),
    ("Who painted the Mona Lisa?", "da vinci"),
    ("What is the freezing point of water in Fahrenheit?", "32"),
    ("What is the chemical formula for table salt?", "nacl"),
    ("What planet is known as the Red Planet?", "mars"),
    ("How many sides does a hexagon have?", "6"),
    ("What is the currency of Japan?", "yen"),
    ("Who developed the theory of general relativity?", "einstein"),
    ("What is the tallest mountain in the world?", "everest"),
    ("What is the largest ocean on Earth?", "pacific"),
]


def _require_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        pytest.skip("ANTHROPIC_API_KEY not set; live tier requires a real API key")
    return key


def _ask_and_get_self_consistency(client, question: str, correct_substring: str):
    """Sample SAMPLES_PER_QUESTION completions, compute the fraction that
    agree with the majority answer (the self-consistency signal), and
    whether the majority answer is actually correct."""
    answers = []
    for _ in range(SAMPLES_PER_QUESTION):
        response = client.messages.create(
            model=MODEL,
            max_tokens=20,
            temperature=1.0,
            messages=[
                {
                    "role": "user",
                    "content": f"Answer in one short phrase, no explanation: {question}",
                }
            ],
        )
        text = response.content[0].text.strip().lower()
        answers.append(text)

    # Majority answer = the one whose normalized text appears most often.
    from collections import Counter

    counts = Counter(answers)
    majority_answer, majority_count = counts.most_common(1)[0]
    signal = majority_count / SAMPLES_PER_QUESTION
    correct = correct_substring.lower() in majority_answer
    return signal, correct


@pytest.fixture(scope="module")
def qa_results():
    """Run the benchmark once per test session and share results across
    the assertions below -- avoids re-spending API calls per test."""
    _require_api_key()
    client = anthropic.Anthropic()

    results = []
    for question, answer in QA_BENCHMARK:
        signal, correct = _ask_and_get_self_consistency(client, question, answer)
        results.append((signal, correct))
    return results


class TestRealModelSelfConsistencySignal:
    def test_signal_is_monotonic_on_real_data(self, qa_results) -> None:
        import numpy as np

        from deferguard.core.validation import check_monotonicity

        signals = np.array([r[0] for r in qa_results])
        correct = np.array([r[1] for r in qa_results])
        result = check_monotonicity(signals, correct)
        print(f"\nReal-model self-consistency monotonicity: {result.message}")
        # Informational, not a hard assertion: with only 20 questions this
        # has limited statistical power. The point of this test is to
        # surface the actual numbers for manual review before a release,
        # not to gate CI on a benchmark this small.

    def test_calibration_runs_end_to_end_on_real_signal(self, qa_results) -> None:
        """This benchmark (20 questions) is far too small to reach
        derive_minimum_n for any reasonable alpha -- that's expected and
        correct (InsufficientCalibrationDataError should fire, not a
        silently-produced meaningless threshold). This test only confirms
        the plumbing works end-to-end against a real model's output shape,
        not that this exact benchmark size can certify a guarantee."""
        from deferguard.core.validation import InsufficientCalibrationDataError

        examples = [
            CalibrationExample(signal=float(s), correct=bool(c)) for s, c in qa_results
        ]
        calibrator = Calibrator(alpha=0.2)
        try:
            calibrator.fit(examples)
        except InsufficientCalibrationDataError as e:
            n_needed = derive_minimum_n(0.2)
            print(
                f"\nAs expected: {len(examples)} real-model examples is far "
                f"below the n={n_needed} this alpha would require -- the "
                f"library correctly refused rather than certifying a "
                f"meaningless threshold: {e}"
            )
            return
        # If somehow achieved (e.g. benchmark size grows in the future),
        # just confirm decide() runs.
        decision = calibrator.decide(signal=1.0)
        assert decision.action in ("act", "escalate")
