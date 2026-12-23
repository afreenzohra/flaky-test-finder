"""Agent 4 - Recommendation Agent: turns suspected causes into concrete engineering actions."""
from __future__ import annotations

from graph.state import FlakyState
from agents.failure_analyzer import DATA, ENVIRONMENT, LOCATOR, NETWORK, RACE, TIMING, UNKNOWN
from services.llm import LLMUnavailableError, ask_llm, redact
from services.scoring import HIGHLY_FLAKY

# category -> list of (area, action)
PLAYBOOK: dict[str, list[tuple[str, str]]] = {
    TIMING: [
        ("Waits", "Replace fixed sleeps with explicit, condition-based waits (element visible/enabled, network idle, "
                  "API response received)."),
        ("Waits", "Wait on application state (spinner gone, data rendered) rather than elapsed time; keep timeouts "
                  "generous but bounded."),
    ],
    RACE: [
        ("Test isolation", "Remove shared mutable state between tests; give each test its own records or run it serially."),
        ("Waits", "Synchronise on the completion signal of the async operation (event/poll on state) before asserting."),
    ],
    DATA: [
        ("Test data", "Generate unique data per run (UUID/timestamp suffix) instead of hard-coded emails/IDs."),
        ("Test data", "Create data in setup via API and clean it up in teardown so tests do not depend on run order."),
        ("Test isolation", "Reset or transaction-roll-back the database between tests."),
    ],
    ENVIRONMENT: [
        ("Environment", "Compare resources (CPU/memory/disk, browser nodes) of the failing environment against the "
                        "healthy ones; pin versions and size containers."),
        ("Retry strategy", "Add an environment health check before the suite so infrastructure faults fail fast and "
                           "are not reported as test failures."),
    ],
    NETWORK: [
        ("Network", "Stub or mock third-party/unstable services in UI tests; keep real-integration checks in a small "
                    "separate contract suite."),
        ("Retry strategy", "Retry only the idempotent network call (bounded, with backoff) inside the framework - not "
                           "the whole test."),
    ],
    LOCATOR: [
        ("Locators", "Use stable, purpose-built locators (data-testid / role+name) instead of positional CSS/XPath."),
        ("Waits", "Re-query elements right before interacting to avoid stale references; wait for the element to be "
                  "actionable, not merely present."),
    ],
    UNKNOWN: [
        ("Observability", "Capture richer failure artefacts (full stack trace, screenshot, console + network logs, "
                          "video) so the next failure is diagnosable."),
        ("Retry strategy", "Re-run this test in a loop (e.g. 50x) locally and in CI to reproduce and bisect the cause."),
    ],
}

PRIORITY_BY_CONFIDENCE = {"high": "High", "medium": "Medium", "low": "Low"}


def recommend_for_test(result: dict, analysis: dict) -> list[dict]:
    recs: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for cause in analysis.get("suspected_causes", []):
        for area, action in PLAYBOOK.get(cause["category"], PLAYBOOK[UNKNOWN]):
            if (area, action) in seen:
                continue
            seen.add((area, action))
            recs.append({"priority": PRIORITY_BY_CONFIDENCE[cause["confidence"]], "area": area,
                         "action": action, "addresses": cause["category"]})

    # Retry-strategy guidance that depends on severity (never a blanket "just add retries").
    if result["classification"] == HIGHLY_FLAKY:
        recs.append({"priority": "High", "area": "Retry strategy", "addresses": "Pipeline health",
                     "action": "Quarantine this test (run non-blocking, tracked) until fixed so it stops eroding "
                               "trust in the pipeline; do not mask it with unlimited retries."})
    else:
        recs.append({"priority": "Low", "area": "Retry strategy", "addresses": "Pipeline health",
                     "action": "If a stop-gap is needed, allow at most one automatic retry and report retried "
                               "passes as flaky so the root cause stays visible."})
    order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(recs, key=lambda r: order[r["priority"]])


def recommendation_node(state: FlakyState) -> dict:
    results = {r["test_name"]: r for r in state.get("test_results", [])}
    analyses = state.get("analyses", {})
    recommendations: dict[str, list[dict]] = {}
    warnings: list[str] = []
    use_llm = bool(state.get("use_llm"))
    llm_down = False

    for name in state.get("flaky_tests", []):
        analysis = analyses.get(name) or {"suspected_causes": [{"category": UNKNOWN, "confidence": "low"}]}
        recs = recommend_for_test(results[name], analysis)
        if use_llm and not llm_down:
            causes = ", ".join(c["category"] for c in analysis["suspected_causes"])
            try:
                text = ask_llm(
                    "You are a senior QA automation engineer. Reply with ONE concrete, test-specific fix.",
                    f"Test '{name}' is {results[name]['classification']}. Suspected causes: {causes}. "
                    f"Top errors: {[redact(e['message']) for e in analysis.get('top_errors', [])][:3]}. "
                    "Give one specific code-level fix in <=60 words.")
                recs.insert(0, {"priority": "High", "area": "AI suggestion", "addresses": causes, "action": text})
            except LLMUnavailableError as exc:
                warnings.append(f"LLM recommendations unavailable ({redact(str(exc))}); using the rule playbook.")
                llm_down = True
        recommendations[name] = recs

    return {
        "recommendations": recommendations,
        "warnings": warnings,
        "trace": [f"recommendation: generated fixes for {len(recommendations)} test(s)"],
    }
