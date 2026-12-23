"""Deterministic, explainable flakiness scoring.

A test is *flaky* when it both passes and fails **intermittently**. That is deliberately
different from a test that is simply broken:

* never passes                      -> ``Consistently Failing`` (a real failure, not flakiness)
* one clean switch (PPPPFFFF)       -> regression (``Consistently Failing``) or recovered (``Stable``)
* repeated PASS<->FAIL switching    -> flaky, scored 0-100

Score = 100 * (FLIP_WEIGHT * flip_rate + BALANCE_WEIGHT * balance)

* flip_rate : PASS<->FAIL transitions / (runs - 1)  -> how often the outcome changes between runs
* balance   : 2 * min(pass_rate, fail_rate)         -> 1.0 at a 50/50 split, ~0 when failures are rare/dominant
"""
from __future__ import annotations

from typing import Sequence

FLIP_WEIGHT = 0.6
BALANCE_WEIGHT = 0.4

DEFAULT_MIN_RUNS = 5
HIGHLY_FLAKY_THRESHOLD = 60.0  # intermittent tests below this are "Potentially Flaky"

STABLE = "Stable"
POTENTIALLY_FLAKY = "Potentially Flaky"
HIGHLY_FLAKY = "Highly Flaky"
CONSISTENTLY_FAILING = "Consistently Failing"
INSUFFICIENT_DATA = "Insufficient Data"

CLASSIFICATIONS = [STABLE, POTENTIALLY_FLAKY, HIGHLY_FLAKY, CONSISTENTLY_FAILING, INSUFFICIENT_DATA]
FLAKY_CLASSIFICATIONS = (POTENTIALLY_FLAKY, HIGHLY_FLAKY)


def compute_metrics(statuses: Sequence[str]) -> dict:
    """Metrics from a time-ordered sequence of ``PASS``/``FAIL`` outcomes (skips already removed)."""
    seq = [s.upper() for s in statuses]
    bad = [s for s in seq if s not in ("PASS", "FAIL")]
    if bad:
        raise ValueError(f"statuses must be PASS or FAIL, got: {sorted(set(bad))}")

    runs = len(seq)
    passes = seq.count("PASS")
    fails = seq.count("FAIL")
    transitions = sum(1 for a, b in zip(seq, seq[1:]) if a != b)

    longest_fail_streak = streak = 0
    for s in seq:
        streak = streak + 1 if s == "FAIL" else 0
        longest_fail_streak = max(longest_fail_streak, streak)

    pass_rate = passes / runs if runs else 0.0
    fail_rate = fails / runs if runs else 0.0
    return {
        "runs": runs,
        "passes": passes,
        "fails": fails,
        "pass_rate": round(pass_rate * 100, 1),
        "fail_rate": round(fail_rate * 100, 1),
        "transitions": transitions,
        "flip_rate": round(transitions / (runs - 1), 3) if runs > 1 else 0.0,
        "longest_fail_streak": longest_fail_streak,
        "first_status": seq[0] if seq else None,
        "last_status": seq[-1] if seq else None,
    }


def flakiness_score(metrics: dict) -> float:
    """0-100. Zero for tests that never change outcome or change it only once (regression/fix)."""
    runs, passes, fails = metrics["runs"], metrics["passes"], metrics["fails"]
    if runs < 2 or passes == 0 or fails == 0 or metrics["transitions"] <= 1:
        return 0.0
    flip_rate = metrics["transitions"] / (runs - 1)
    balance = 2 * min(passes / runs, fails / runs)
    return round(100 * (FLIP_WEIGHT * flip_rate + BALANCE_WEIGHT * balance), 1)


def detect_pattern(metrics: dict, min_runs: int = DEFAULT_MIN_RUNS) -> str:
    """Human-readable behaviour pattern used in explanations."""
    if metrics["runs"] < min_runs:
        return "insufficient_history"
    if metrics["fails"] == 0:
        return "always_passing"
    if metrics["passes"] == 0:
        return "always_failing"
    if metrics["transitions"] == 1:
        return "regression" if metrics["last_status"] == "FAIL" else "recovered"
    return "intermittent"


def classify(metrics: dict, min_runs: int = DEFAULT_MIN_RUNS, score: float | None = None) -> str:
    pattern = detect_pattern(metrics, min_runs)
    if pattern == "insufficient_history":
        return INSUFFICIENT_DATA
    if pattern in ("always_failing", "regression"):
        return CONSISTENTLY_FAILING
    if pattern in ("always_passing", "recovered"):
        return STABLE
    score = flakiness_score(metrics) if score is None else score
    if score >= HIGHLY_FLAKY_THRESHOLD:
        return HIGHLY_FLAKY
    # Intermittent behaviour (>= 2 switches) is never "Stable", even when the score is low:
    # a rare isolated failure is still an unexplained failure.
    return POTENTIALLY_FLAKY


def explain(metrics: dict, classification: str, score: float, min_runs: int = DEFAULT_MIN_RUNS) -> str:
    """One-sentence, evidence-based reason for the classification."""
    pattern = detect_pattern(metrics, min_runs)
    base = (
        f"{metrics['runs']} runs: {metrics['passes']} pass / {metrics['fails']} fail "
        f"({metrics['transitions']} PASS<->FAIL switches)"
    )
    if pattern == "insufficient_history":
        return f"{base}. Needs at least {min_runs} runs before a verdict is reliable."
    if pattern == "always_failing":
        return f"{base}. Never passes - this is a consistent failure, not flakiness."
    if pattern == "regression":
        return f"{base}. One clean switch to failing - looks like a regression, not flakiness."
    if pattern == "recovered":
        return f"{base}. One clean switch to passing - the failure appears fixed."
    if pattern == "always_passing":
        return f"{base}. No failures observed."
    return f"{base}. Flakiness score {score}/100 -> {classification}."
