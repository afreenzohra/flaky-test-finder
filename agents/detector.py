"""Agent 2 - Flaky Test Detector: deterministic, rule-based detection (no LLM involved)."""
from __future__ import annotations

import pandas as pd

from graph.state import FlakyState
from services import scoring


def analyze_test(name: str, group: pd.DataFrame, min_runs: int = scoring.DEFAULT_MIN_RUNS) -> dict:
    """Metrics, score and classification for one test. ``group`` is that test's rows."""
    group = group.sort_values("timestamp", kind="stable")
    skipped = int((group["status"] == "SKIP").sum())
    executed = group[group["status"].isin(["PASS", "FAIL"])]

    metrics = scoring.compute_metrics(executed["status"].tolist())
    score = scoring.flakiness_score(metrics)
    classification = scoring.classify(metrics, min_runs, score)

    span_days = max((executed["timestamp"].max() - executed["timestamp"].min()).total_seconds() / 86400, 1.0) \
        if len(executed) else 1.0
    return {
        "test_name": name,
        **metrics,
        "skipped": skipped,
        "runs_per_day": round(metrics["runs"] / span_days, 2),
        "flakiness_score": score,
        "classification": classification,
        "pattern": scoring.detect_pattern(metrics, min_runs),
        "explanation": scoring.explain(metrics, classification, score, min_runs),
        "history": "".join("P" if s == "PASS" else "F" for s in executed["status"]),
        "environments": sorted(executed["environment"].unique().tolist()),
        "first_seen": executed["timestamp"].min().strftime("%Y-%m-%d %H:%M") if len(executed) else "",
        "last_seen": executed["timestamp"].max().strftime("%Y-%m-%d %H:%M") if len(executed) else "",
    }


def detect_flaky_tests(df: pd.DataFrame, min_runs: int = scoring.DEFAULT_MIN_RUNS) -> list[dict]:
    results = [analyze_test(name, g, min_runs) for name, g in df.groupby("test_name", sort=True)]
    return sorted(results, key=lambda r: (-r["flakiness_score"], r["test_name"]))


def detector_node(state: FlakyState) -> dict:
    min_runs = int(state.get("min_runs") or scoring.DEFAULT_MIN_RUNS)
    results = detect_flaky_tests(state["df"], min_runs)
    flaky = [r["test_name"] for r in results if r["classification"] in scoring.FLAKY_CLASSIFICATIONS]
    counts = {c: sum(1 for r in results if r["classification"] == c) for c in scoring.CLASSIFICATIONS}
    return {
        "test_results": results,
        "flaky_tests": flaky,
        "trace": [f"detector: {len(results)} tests -> " + ", ".join(f"{k}={v}" for k, v in counts.items() if v)],
    }
