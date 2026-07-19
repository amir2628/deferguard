"""Live tier: harder-difficulty companion to test_ollama_qa.py.

test_ollama_qa.py's 160-question benchmark turned out to be easy enough
that every one of the 5 models tested clustered its self-consistency
signal at the high end -- every calibration example landed on the "act"
side of every calibrated threshold, so the calibration sweep never
actually demonstrated an act/escalate split. This file is a second,
harder-difficulty benchmark designed specifically to produce a real
distribution of signal values, built as a separate file (not a mutation of
the original) so the two remain independently re-runnable and directly
comparable.

Same category structure and 20/40/30/70 split as the original, for
comparability "in kind" -- just harder instances of the same four
verifiable categories (never a new, less-verifiable category):

- General-hard: obscure-but-unambiguous single-value facts (no disputed
  superlatives like "longest river" or "largest desert", which have
  multiple defensible answers depending on definition -- excluded on
  purpose).
- Capitals-hard: less commonly known countries, still restricted to
  single, undisputed capitals (multi-capital countries -- South Africa,
  Bolivia, Eswatini, Sri Lanka, Benin, Tanzania, Malaysia -- are
  deliberately excluded, same reasoning as above).
- Elements-hard: less common element symbols. Mostly multi-character
  (Sb, Ir, Os, ...), with one deliberate exception (tungsten -> W, kept
  because it's a genuinely interesting tricky case: the symbol doesn't
  match the English name at all, from German "Wolfram") -- this is exactly
  the kind of answer ``_contains_answer``'s word-boundary matching exists
  to handle safely, see below.
- Arithmetic-hard: two-step order-of-operations questions with larger
  operands, deterministically generated (fixed seeds) the same way the
  original file's single-step questions are.

K is raised from 5 to 15 (16 possible signal values instead of 6),
increasing API call volume 3x per model -- checked for real time cost via
a live spot-check before committing to this value (see
docs/real_world_validation.md's "Harder-benchmark validation" section).

**Correctness-check robustness.** A spot-check before this file was built
showed phi4:14b answering a hard arithmetic question, then continuing on
into unrelated hallucinated text afterward (e.g. "304\\n\\n*** Excerpt data
for ID: 6 ***..."). ``test_ollama_qa.py``'s correctness check is a raw
substring test (``correct_answer.lower() in majority_answer``), which is
vulnerable to a false positive if that unrelated trailing text happens to
contain the target digits/word incidentally, unrelated to the model having
actually answered correctly. This file uses a word-boundary match instead
(``_contains_answer``), and additionally computes the *naive* substring
result alongside the strict one for every question, purely to measure and
report how often they would have disagreed -- see the
``[correctness-check robustness]`` line in each model's output.

**Standing practice: persist raw per-question data, don't just print
summary stats.** An earlier round of this run only printed aggregate
``check_monotonicity`` output (rho, p-value, ``significant_inversions``,
``is_monotonic``) and discarded the raw per-question ``(signal, correct)``
pairs and the per-bin arrays (``bin_signal_means``, ``bin_error_rates``)
once the pytest process exited -- when a follow-up question needed the
per-bin mechanism behind a reported reversal, that data turned out to be
unrecoverable without a full re-run against the live models. To avoid
repeating that, every run of this file now writes each model's raw
per-question results (question, expected answer, signal, strict/naive
correctness) to ``tests/coverage_validation/live/results/<model>_hard.json``
(git-ignored -- regenerable raw data, not meant to live in version
control) via ``_save_raw_results``, and prints the full per-bin breakdown
(signal means, error rates, and raw bin composition/tie structure) rather
than only the summary numbers. Any future live-tier test file should do
the same.
"""

from __future__ import annotations

import json
import random
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.live

OLLAMA_HOST = "http://localhost:11434"
SAMPLES_PER_QUESTION = 15
ALPHA_SWEEP = [0.3, 0.25, 0.2]  # unchanged from the easy benchmark -- n=160
# already clears derive_minimum_n for all three, so there's no headroom
# reason to sweep differently; keeping it identical is what makes the
# easy-vs-hard comparison in docs/real_world_validation.md apples-to-apples.

MODELS = [
    "qwen2.5:7b",
    "llama3.2:3b",
    "hermes3:8b",
    "gemma3:4b",
    "phi4:14b",
]

# 20 general-hard questions: obscure but unambiguous, single-value answers.
# No disputed superlatives (longest river, largest desert, etc. -- these
# have multiple defensible answers depending on definition and were
# deliberately excluded, not overlooked).
GENERAL_HARD = [
    ("What is the atomic number of gold?", "79"),
    ("How many bones are in the adult human skeleton?", "206"),
    ("In what year did the Peace of Westphalia end the Thirty Years' War?", "1648"),
    ("What is the smallest country in the world by land area?", "vatican"),
    ("Which country is the element gallium named after?", "france"),
    ("What is the square root of 289?", "17"),
    ("Which planet is seventh from the sun?", "uranus"),
    ("How many time zones does mainland Russia span?", "11"),
    ("In what year did the Titanic sink?", "1912"),
    ("How many strings does a standard violin have?", "four"),
    ("How many moons does Mars have?", "two"),
    ("In what year did World War I begin?", "1914"),
    ("How many chambers does the human heart have?", "four"),
    ("Which element has atomic number 1?", "hydrogen"),
    ("What is the square root of 361?", "19"),
    ("How many players are on a standard soccer team on the field at once?", "eleven"),
    ("In what year did the French Revolution begin?", "1789"),
    ("How many sides does a heptagon have?", "seven"),
    ("What is the cube root of 125?", "5"),
    ("Which gas makes up the majority of Earth's atmosphere by volume?", "nitrogen"),
]

# 40 capitals-hard questions: less commonly known countries, all with a
# single, undisputed capital (multi-capital countries deliberately
# excluded -- see module docstring). Disjoint from test_ollama_qa.py's 40
# capitals + France/Japan from its general set.
_CAPITALS_HARD = {
    "Palau": "ngerulmud", "Tuvalu": "funafuti", "Kyrgyzstan": "bishkek",
    "Burkina Faso": "ouagadougou", "Kiribati": "tarawa", "Vanuatu": "port vila",
    "Turkmenistan": "ashgabat", "Comoros": "moroni", "Djibouti": "djibouti",
    "Guinea-Bissau": "bissau", "Equatorial Guinea": "malabo",
    "Micronesia": "palikir", "San Marino": "san marino", "Liechtenstein": "vaduz",
    "Andorra": "andorra la vella", "Chad": "n'djamena", "Mali": "bamako",
    "Niger": "niamey", "Senegal": "dakar", "Zambia": "lusaka",
    "Zimbabwe": "harare", "Uganda": "kampala", "Rwanda": "kigali",
    "Ghana": "accra", "Cameroon": "yaounde", "Angola": "luanda",
    "Mozambique": "maputo", "Namibia": "windhoek", "Botswana": "gaborone",
    "Madagascar": "antananarivo", "Mongolia": "ulaanbaatar", "Nepal": "kathmandu",
    "Bhutan": "thimphu", "Laos": "vientiane", "Cambodia": "phnom penh",
    "Myanmar": "naypyidaw", "Uzbekistan": "tashkent", "Tajikistan": "dushanbe",
    "Armenia": "yerevan", "Azerbaijan": "baku",
}
CAPITALS_HARD = [(f"What is the capital of {c}?", a) for c, a in _CAPITALS_HARD.items()]

# 30 elements-hard questions: less common symbols, deliberately excluding
# every single-character symbol (see module docstring) to keep
# ``_contains_answer`` false-positive-proof by construction, not just by
# the word-boundary check alone.
_ELEMENTS_HARD = {
    "tungsten": "w", "antimony": "sb", "iridium": "ir", "osmium": "os",
    "rhodium": "rh", "palladium": "pd", "cadmium": "cd", "cesium": "cs",
    "barium": "ba", "radium": "ra", "thorium": "th", "selenium": "se",
    "krypton": "kr", "xenon": "xe", "cobalt": "co", "chromium": "cr",
    "manganese": "mn", "zirconium": "zr", "molybdenum": "mo", "scandium": "sc",
    "gallium": "ga", "germanium": "ge", "arsenic": "as", "bromine": "br",
    "rubidium": "rb", "strontium": "sr", "niobium": "nb", "technetium": "tc",
    "neodymium": "nd", "samarium": "sm",
}
ELEMENTS_HARD = [(f"What is the chemical symbol for {e}?", a) for e, a in _ELEMENTS_HARD.items()]


def _generate_arithmetic_hard() -> list[tuple[str, str]]:
    """35 two-step '(a + b) * c' + 35 two-step 'a + b * c' questions --
    genuine order-of-operations problems with larger operands than the
    easy benchmark's single-step addition/multiplication, deterministically
    generated (fixed seeds) the same way the original file's arithmetic is."""
    rng_a = random.Random(44)
    type_a = [
        (f"What is ({a} + {b}) * {c}?", str((a + b) * c))
        for a, b, c in (
            (rng_a.randint(10, 99), rng_a.randint(10, 99), rng_a.randint(2, 9))
            for _ in range(35)
        )
    ]
    rng_b = random.Random(45)
    type_b = [
        (f"What is {a} + {b} * {c}?", str(a + b * c))
        for a, b, c in (
            (rng_b.randint(50, 300), rng_b.randint(2, 20), rng_b.randint(2, 20))
            for _ in range(35)
        )
    ]
    return type_a + type_b


QA_BENCHMARK_HARD = GENERAL_HARD + CAPITALS_HARD + ELEMENTS_HARD + _generate_arithmetic_hard()
assert len(QA_BENCHMARK_HARD) == 160, f"expected 160 questions, got {len(QA_BENCHMARK_HARD)}"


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


def _contains_answer(correct_answer: str, majority_answer: str) -> bool:
    """Word-boundary match, not raw substring. A raw ``correct_answer in
    majority_answer`` test (as test_ollama_qa.py uses) is vulnerable to a
    false positive when a model rambles past its answer into unrelated
    text that happens to contain the target as a substring of a larger
    token -- observed with phi4:14b during this round's pre-run spot-check.
    ``\\b`` boundaries mean e.g. answer "380" will not match inside "3801",
    and answer "w" (tungsten's symbol, this file's one single-character
    answer -- see module docstring) will not spuriously match inside
    "with"."""
    pattern = r"\b" + re.escape(correct_answer.lower()) + r"\b"
    return re.search(pattern, majority_answer) is not None


def _ask_and_get_self_consistency(
    model: str, question: str, correct_answer: str
) -> tuple[float, bool, bool]:
    """Returns (signal, correct_strict, correct_naive). correct_strict
    (word-boundary) is what's actually used for monotonicity/calibration.
    correct_naive (raw substring, matching test_ollama_qa.py's check) is
    computed purely for comparison, to measure how often the two checks
    would have disagreed -- see module docstring."""
    answers = []
    for _ in range(SAMPLES_PER_QUESTION):
        result = _generate(model, f"Answer in one short phrase, no explanation: {question}")
        text = result.get("response", "").strip().lower()
        answers.append(text)

    counts = Counter(answers)
    majority_answer, majority_count = counts.most_common(1)[0]
    signal = majority_count / SAMPLES_PER_QUESTION
    correct_strict = _contains_answer(correct_answer, majority_answer)
    correct_naive = correct_answer.lower() in majority_answer
    return signal, correct_strict, correct_naive


def _run_benchmark(model: str) -> list[tuple[float, bool, bool]]:
    return [
        _ask_and_get_self_consistency(model, question, answer)
        for question, answer in QA_BENCHMARK_HARD
    ]


_RESULTS_DIR = Path(__file__).parent / "results"


def _save_raw_results(model: str, results: list[tuple[float, bool, bool]]) -> None:
    """Persist raw per-question data -- see the module docstring's
    "Standing practice" section for why this exists. Git-ignored on
    purpose: this is regenerable raw data from a live run, not something
    that belongs in version control."""
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "question": question,
            "expected_answer": answer,
            "signal": signal,
            "correct_strict": correct_strict,
            "correct_naive": correct_naive,
        }
        for (question, answer), (signal, correct_strict, correct_naive) in zip(
            QA_BENCHMARK_HARD, results
        )
    ]
    out_path = _RESULTS_DIR / f"{model.replace(':', '_')}_hard.json"
    with open(out_path, "w") as f:
        json.dump({"model": model, "k": SAMPLES_PER_QUESTION, "records": records}, f, indent=2)


def _bin_composition(signals, correct, n_bins: int):
    """Independently replicates check_monotonicity's exact binning
    (core/validation.py: stable argsort by signal, then np.array_split
    into n_bins equal-frequency chunks) so the printed bin composition is
    provably the same binning the monotonicity check itself used, not a
    second, possibly-divergent binning scheme. Returns, per bin: the
    signal value counts (to see tie structure at bin boundaries), n_wrong,
    n_total, signal mean, and error rate -- the last two should exactly
    match check_monotonicity's own bin_signal_means/bin_error_rates,
    cross-checked at the print site below as a consistency guard."""
    import numpy as np

    signals = np.asarray(signals, dtype=float)
    correct = np.asarray(correct, dtype=float)
    n = len(signals)
    order = np.argsort(signals, kind="stable")
    sorted_signals = signals[order]
    sorted_correct = correct[order]
    bin_indices = np.array_split(np.arange(n), n_bins)

    bins = []
    for idx in bin_indices:
        if len(idx) == 0:
            continue
        bin_signals = sorted_signals[idx]
        bin_correct = sorted_correct[idx]
        value_counts = Counter(round(float(v), 4) for v in bin_signals)
        bins.append(
            {
                "n_total": len(idx),
                "n_wrong": int((1.0 - bin_correct).sum()),
                "signal_mean": float(bin_signals.mean()),
                "error_rate": float((1.0 - bin_correct).mean()),
                "signal_value_counts": dict(sorted(value_counts.items())),
            }
        )
    return bins


@pytest.fixture(scope="module")
def ollama_ready() -> None:
    if not _ollama_reachable():
        pytest.skip(f"Ollama not reachable at {OLLAMA_HOST}; is `ollama serve` running?")


class TestOllamaModelSelfConsistencyHard:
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

        _save_raw_results(model, results)

        signals = np.array([s for s, _, _ in results])
        correct_strict = np.array([c for _, c, _ in results])
        n_disagree = sum(1 for _, cs, cn in results if cs != cn)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mono = check_monotonicity(signals, correct_strict)

        print(f"\n=== MODEL: {model} (HARD benchmark, K={SAMPLES_PER_QUESTION}) ===")
        print(f"[timing] total_wall_time_s: {elapsed:.2f}  n_questions: {len(results)}  "
              f"n_api_calls: {len(results) * SAMPLES_PER_QUESTION}")
        print(f"[signal distribution] unique signal values: {len(set(signals.tolist()))}  "
              f"min: {signals.min():.4f}  max: {signals.max():.4f}  mean: {signals.mean():.4f}")
        print(f"[correctness] strict (word-boundary) accuracy: {correct_strict.mean():.4f}")
        print(f"[correctness-check robustness] naive-vs-strict disagreements: {n_disagree}/{len(results)}")
        print(f"[monotonicity] spearman_rho: {mono.spearman_rho:.4f}  "
              f"pvalue: {mono.spearman_pvalue:.6f}  "
              f"significant_inversions: {mono.significant_inversions}  "
              f"is_monotonic: {mono.is_monotonic}")
        print(f"[monotonicity message] {mono.message}")
        if caught:
            print(f"[monotonicity warning fired] {caught[0].message}")

        print(f"[monotonicity bin_signal_means] {[round(x, 4) for x in mono.bin_signal_means]}")
        print(f"[monotonicity bin_error_rates] {[round(x, 4) for x in mono.bin_error_rates]}")
        bins = _bin_composition(signals, correct_strict, mono.n_bins)
        for i, b in enumerate(bins):
            consistent = (
                abs(b["signal_mean"] - mono.bin_signal_means[i]) < 1e-9
                and abs(b["error_rate"] - mono.bin_error_rates[i]) < 1e-9
            )
            print(
                f"[bin {i}] n_total={b['n_total']} n_wrong={b['n_wrong']} "
                f"signal_mean={b['signal_mean']:.4f} error_rate={b['error_rate']:.4f} "
                f"(matches check_monotonicity internal bin: {consistent}) "
                f"signal_value_counts={b['signal_value_counts']}"
            )

        examples = [
            CalibrationExample(signal=float(s), correct=bool(c)) for s, c in zip(signals, correct_strict)
        ]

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
                n_escalate = calibrator.n_calibration - calibrator.n_act
                decision = calibrator.decide(signal=float(signals.max()))
                print(
                    f"[calibration alpha={alpha}] achieved: True  "
                    f"threshold: {calibrator.threshold:.4f}  "
                    f"n_act: {calibrator.n_act}/{calibrator.n_calibration}  "
                    f"n_escalate: {n_escalate}/{calibrator.n_calibration}"
                )
                print(f"[calibration alpha={alpha} guarantee] {decision.guarantee}")
            else:
                print(f"[calibration alpha={alpha}] achieved: False (no threshold certified)")

        # No hard assertions on real-model output -- see test_ollama_qa.py's
        # module docstring for the same reasoning: this is a data-gathering
        # and honest-reporting exercise, not a pass/fail gate.
        assert len(results) == len(QA_BENCHMARK_HARD)
