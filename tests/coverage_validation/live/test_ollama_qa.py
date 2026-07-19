"""Live tier: validate DeferGuard against real, locally-running open-weight
models via Ollama -- not synthetic data, and not the Anthropic API tier
(``test_real_model_qa.py``), which needs a cloud API key and a paid model.
This is DeferGuard's equivalent of the "real HTTP requests to a real
running model, real accept/escalate decisions" validation pattern.

Opt-in only, same convention as the rest of the live tier: skipped by
default in every normal test run --

    pytest tests/coverage_validation/live -m live

-- and even then, every test here additionally skips itself unless Ollama's
local REST API is reachable at ``http://localhost:11434`` (i.e. ``ollama
serve`` running) and the relevant model has already been pulled
(``ollama pull <model>``). No pip dependency beyond the standard library is
needed -- Ollama's API is called via ``urllib.request``, so this is
actually leaner than the Anthropic-tier test (which needs the optional
``anthropic`` SDK).

What this validates that neither the synthetic suite nor the Anthropic-tier
live test can: whether self-consistency behaves like a usable, sufficiently
monotone confidence signal for real, small, locally-runnable open-weight
models -- not just a single frontier cloud model. Full write-up with real
results: docs/real_world_validation.md.
"""

from __future__ import annotations

import json
import random
import urllib.error
import urllib.request
from collections import Counter

import pytest

pytestmark = pytest.mark.live

OLLAMA_HOST = "http://localhost:11434"
SAMPLES_PER_QUESTION = 5
ALPHA_SWEEP = [0.3, 0.25, 0.2]  # tightest-to-loosest attempted, in report order

MODELS = [
    "qwen2.5:7b",
    "llama3.2:3b",
    "hermes3:8b",
    "phi4:14b",
    "gemma3:4b",
]

# 20 general-knowledge questions, reused verbatim from the Anthropic-tier
# benchmark (test_real_model_qa.py) for continuity/comparability.
GENERAL_KNOWLEDGE = [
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

# 40 world-capital questions -- unambiguous, single-capital countries only
# (France and Japan excluded, already covered above).
_CAPITALS = {
    "Germany": "berlin", "Italy": "rome", "Spain": "madrid", "Portugal": "lisbon",
    "United Kingdom": "london", "Canada": "ottawa", "Australia": "canberra",
    "Egypt": "cairo", "Russia": "moscow", "China": "beijing", "India": "new delhi",
    "Brazil": "brasilia", "Mexico": "mexico city", "Argentina": "buenos aires",
    "Greece": "athens", "Turkey": "ankara", "Poland": "warsaw", "Sweden": "stockholm",
    "Norway": "oslo", "Finland": "helsinki", "Denmark": "copenhagen",
    "Netherlands": "amsterdam", "Belgium": "brussels", "Switzerland": "bern",
    "Austria": "vienna", "Ireland": "dublin", "South Korea": "seoul",
    "Thailand": "bangkok", "Vietnam": "hanoi", "Indonesia": "jakarta",
    "Philippines": "manila", "Kenya": "nairobi", "Nigeria": "abuja",
    "Morocco": "rabat", "Saudi Arabia": "riyadh", "Jordan": "amman",
    "Iceland": "reykjavik", "New Zealand": "wellington", "Cuba": "havana",
    "Peru": "lima",
}
CAPITALS = [(f"What is the capital of {c}?", a) for c, a in _CAPITALS.items()]

# 30 chemical-element-symbol questions (gold excluded, already covered above).
_ELEMENTS = {
    "hydrogen": "h", "helium": "he", "lithium": "li", "carbon": "c",
    "nitrogen": "n", "oxygen": "o", "sodium": "na", "magnesium": "mg",
    "aluminum": "al", "silicon": "si", "phosphorus": "p", "sulfur": "s",
    "chlorine": "cl", "potassium": "k", "calcium": "ca", "iron": "fe",
    "copper": "cu", "zinc": "zn", "silver": "ag", "tin": "sn", "iodine": "i",
    "mercury": "hg", "lead": "pb", "uranium": "u", "nickel": "ni",
    "platinum": "pt", "titanium": "ti", "neon": "ne", "argon": "ar",
    "boron": "b",
}
ELEMENTS = [(f"What is the chemical symbol for {e}?", a) for e, a in _ELEMENTS.items()]


def _generate_arithmetic() -> list[tuple[str, str]]:
    """35 addition + 35 multiplication questions, deterministically
    generated (fixed seeds) rather than hand-enumerated -- unambiguous,
    exactly reproducible, and free of manual-authorship error at this
    scale. Small integer ranges keep answers short and unambiguous."""
    rng_add = random.Random(42)
    addition = [
        (f"What is {a} + {b}?", str(a + b))
        for a, b in ((rng_add.randint(2, 97), rng_add.randint(2, 97)) for _ in range(35))
    ]
    rng_mul = random.Random(43)
    multiplication = [
        (f"What is {a} times {b}?", str(a * b))
        for a, b in ((rng_mul.randint(2, 30), rng_mul.randint(2, 30)) for _ in range(35))
    ]
    return addition + multiplication


QA_BENCHMARK = GENERAL_KNOWLEDGE + CAPITALS + ELEMENTS + _generate_arithmetic()
assert len(QA_BENCHMARK) == 160, f"expected 160 questions, got {len(QA_BENCHMARK)}"


def _ollama_reachable() -> bool:
    try:
        urllib.request.urlopen(f"{OLLAMA_HOST}/api/version", timeout=2)
        return True
    except (urllib.error.URLError, OSError):
        return False


def _model_available(model: str) -> bool:
    try:
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/show",
            data=json.dumps({"model": model}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=5)
        return True
    except (urllib.error.URLError, OSError):
        return False


def _require_ollama_and_model(model: str) -> None:
    if not _ollama_reachable():
        pytest.skip(
            f"Ollama not reachable at {OLLAMA_HOST}; is `ollama serve` running?"
        )
    if not _model_available(model):
        pytest.skip(f"Model {model!r} not pulled locally; run `ollama pull {model}` first.")


def _generate(model: str, prompt: str, num_predict: int = 20, temperature: float = 1.0) -> dict:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
    ).encode()
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/generate", data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def _ask_and_get_self_consistency(model: str, question: str, correct_answer: str) -> tuple[float, bool]:
    """Sample SAMPLES_PER_QUESTION completions, compute the fraction that
    agree with the majority answer (the self-consistency signal), and
    whether the majority answer is actually correct. Mirrors
    test_real_model_qa.py's _ask_and_get_self_consistency exactly, just
    against Ollama's /api/generate instead of the Anthropic SDK."""
    answers = []
    for _ in range(SAMPLES_PER_QUESTION):
        result = _generate(model, f"Answer in one short phrase, no explanation: {question}")
        text = result.get("response", "").strip().lower()
        answers.append(text)

    counts = Counter(answers)
    majority_answer, majority_count = counts.most_common(1)[0]
    signal = majority_count / SAMPLES_PER_QUESTION
    correct = correct_answer.lower() in majority_answer
    return signal, correct


def _run_benchmark(model: str) -> list[tuple[float, bool]]:
    return [
        _ask_and_get_self_consistency(model, question, answer)
        for question, answer in QA_BENCHMARK
    ]


@pytest.fixture(scope="module")
def ollama_ready() -> None:
    if not _ollama_reachable():
        pytest.skip(f"Ollama not reachable at {OLLAMA_HOST}; is `ollama serve` running?")


class TestOllamaModelSelfConsistency:
    @pytest.mark.parametrize("model", MODELS)
    def test_monotonicity_and_calibration(self, ollama_ready, model: str) -> None:
        import time
        import warnings

        import numpy as np

        from deferguard import Calibrator, CalibrationExample
        from deferguard.core.validation import (
            InsufficientCalibrationDataError,
            check_monotonicity,
        )

        if not _model_available(model):
            pytest.skip(f"Model {model!r} not pulled locally; run `ollama pull {model}` first.")

        t0 = time.monotonic()
        results = _run_benchmark(model)
        elapsed = time.monotonic() - t0

        signals = np.array([s for s, _ in results])
        correct = np.array([c for _, c in results])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mono = check_monotonicity(signals, correct)

        print(f"\n=== MODEL: {model} ===")
        print(f"[timing] total_wall_time_s: {elapsed:.2f}  n_questions: {len(results)}  "
              f"n_api_calls: {len(results) * SAMPLES_PER_QUESTION}")
        print(f"[monotonicity] spearman_rho: {mono.spearman_rho:.4f}  "
              f"pvalue: {mono.spearman_pvalue:.6f}  "
              f"significant_inversions: {mono.significant_inversions}  "
              f"is_monotonic: {mono.is_monotonic}")
        print(f"[monotonicity message] {mono.message}")
        if caught:
            print(f"[monotonicity warning fired] {caught[0].message}")

        examples = [CalibrationExample(signal=float(s), correct=bool(c)) for s, c in results]

        for alpha in ALPHA_SWEEP:
            calibrator = Calibrator(alpha=alpha)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    calibrator.fit(examples)
            except InsufficientCalibrationDataError as e:
                print(f"[calibration alpha={alpha}] InsufficientCalibrationDataError: {e}")
                continue

            if calibrator.achieved:
                decision = calibrator.decide(signal=float(signals.max()))
                print(
                    f"[calibration alpha={alpha}] achieved: True  "
                    f"threshold: {calibrator.threshold:.4f}  n_act: {calibrator.n_act}/{calibrator.n_calibration}"
                )
                print(f"[calibration alpha={alpha} guarantee] {decision.guarantee}")
            else:
                print(f"[calibration alpha={alpha}] achieved: False (no threshold certified)")

        # No hard assertions on real-model output: this is a data-gathering
        # and honest-reporting exercise (see docs/real_world_validation.md),
        # not a pass/fail gate on any particular model's behavior. A model
        # with a poorly monotonic signal, or one that never achieves a
        # threshold in the alpha sweep, is a legitimate, useful finding to
        # report, not a test failure to avoid.
        assert len(results) == len(QA_BENCHMARK)
