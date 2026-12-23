"""Agent 3 - Failure Analyzer.

Separates **evidence** (facts measured from the data) from **suspected causes**
(hypotheses that the evidence supports, each with a confidence level). Rules run first
and always; an LLM may optionally add a narrative, but a failing LLM never breaks analysis.
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from graph.state import FlakyState
from services.llm import LLMUnavailableError, ask_llm, redact

TIMING = "Timing / synchronization"
RACE = "Race condition"
DATA = "Test data dependency"
ENVIRONMENT = "Environment instability"
NETWORK = "Network / API instability"
LOCATOR = "Browser / element locator"
UNKNOWN = "Unknown"

# category -> regexes matched case-insensitively against error messages
PATTERNS: dict[str, list[str]] = {
    TIMING: [r"timeout", r"timed out", r"waiting for", r"not (yet )?visible", r"not clickable", r"wait until",
             r"expected .* to (be|become) (visible|present|enabled)", r"animation", r"still loading"],
    RACE: [r"race condition", r"deadlock", r"concurrent", r"out of order", r"version conflict",
           r"optimistic lock", r"already (been )?(modified|locked|processed)", r"\b409\b", r"lost update"],
    DATA: [r"duplicate (key|entry)", r"unique constraint", r"already exists", r"integrityerror",
           r"foreign key", r"record not found", r"no such (user|record|row)", r"stale data", r"fixture",
           r"expected \d+ (rows|items|records) but"],
    ENVIRONMENT: [r"out ?of ?memory", r"oomkilled", r"no space left", r"disk (full|quota)", r"too many open files",
                  r"selenium hub", r"browser (crashed|closed unexpectedly)", r"session not created",
                  r"container .* (exited|killed)", r"cpu throttl", r"resource temporarily unavailable"],
    NETWORK: [r"\b50[234]\b", r"\b429\b", r"bad gateway", r"service unavailable", r"gateway time-?out",
              r"econnreset", r"econnrefused", r"connection (refused|reset|aborted)", r"etimedout",
              r"socket", r"dns", r"name resolution", r"ssl", r"read ?timeout", r"max retries exceeded",
              r"rate limit"],
    LOCATOR: [r"nosuchelement", r"unable to locate", r"no such element", r"stale ?element", r"strict mode violation",
              r"invalid selector", r"locator resolved to", r"element (not found|is not attached|click intercepted)",
              r"elementclickintercepted", r"detached from (the )?dom"],
}
_COMPILED = {cat: [re.compile(p, re.I) for p in pats] for cat, pats in PATTERNS.items()}

TOP_MESSAGES = 5
DURATION_RATIO_THRESHOLD = 1.5
ENV_CONCENTRATION_THRESHOLD = 0.8


def classify_message(message: str) -> list[str]:
    """Return every category whose patterns match ``message`` (may be empty)."""
    if not message:
        return []
    return [cat for cat, regs in _COMPILED.items() if any(r.search(message) for r in regs)]


def _short(msg: str, width: int = 140) -> str:
    first = msg.strip().splitlines()[0] if msg.strip() else ""
    return first if len(first) <= width else first[: width - 1] + "…"


def _confidence(share: float, count: int) -> str:
    if count >= 2 and share >= 0.6:
        return "high"
    if share >= 0.3:
        return "medium"
    return "low"


def analyze_failures(test_name: str, group: pd.DataFrame) -> dict:
    """Rule-based analysis of one test's failures."""
    executed = group[group["status"].isin(["PASS", "FAIL"])]
    fails = executed[executed["status"] == "FAIL"]
    passes = executed[executed["status"] == "PASS"]
    evidence: list[str] = []
    suspected: dict[str, dict] = {}

    def suspect(category: str, confidence: str, reason: str) -> None:
        entry = suspected.setdefault(category, {"category": category, "confidence": confidence, "reasons": []})
        order = {"low": 0, "medium": 1, "high": 2}
        if order[confidence] > order[entry["confidence"]]:
            entry["confidence"] = confidence
        entry["reasons"].append(reason)

    if fails.empty:
        return {"test_name": test_name, "evidence": ["No failures recorded."], "suspected_causes": [],
                "top_errors": [], "failures_by_environment": {}, "llm_summary": None}

    # ---- evidence 1: error messages
    messages = [m for m in fails["error_message"].tolist()]
    with_msg = [m for m in messages if m.strip()]
    top_errors = [{"message": m, "count": c} for m, c in Counter(_short(x) for x in with_msg).most_common(TOP_MESSAGES)]
    if not with_msg:
        evidence.append(f"{len(fails)} failure(s) recorded but none include an error message.")
    else:
        evidence.append(f"{len(with_msg)} of {len(fails)} failure(s) include an error message; "
                        f"{len(top_errors)} distinct pattern(s) seen.")
        if len(top_errors) > 1:
            evidence.append("Failures do not share a single error message (varied failure modes).")

    cat_counts: Counter = Counter()
    for m in with_msg:
        for cat in classify_message(m):
            cat_counts[cat] += 1
    for cat, count in cat_counts.most_common():
        share = count / len(with_msg)
        evidence.append(f"{count}/{len(with_msg)} error message(s) match {cat.lower()} signatures.")
        suspect(cat, _confidence(share, count), f"{count}/{len(with_msg)} failures have {cat.lower()} error signatures")

    # ---- evidence 2: environment concentration
    by_env = fails["environment"].value_counts().to_dict()
    envs_total = executed["environment"].nunique()
    if envs_total > 1 and len(fails) >= 2:
        env, n = max(by_env.items(), key=lambda kv: kv[1])
        share = n / len(fails)
        env_runs = executed[executed["environment"] == env]
        env_fail_rate = (env_runs["status"] == "FAIL").mean()
        other = executed[executed["environment"] != env]
        other_fail_rate = (other["status"] == "FAIL").mean() if len(other) else 0.0
        if share >= ENV_CONCENTRATION_THRESHOLD:
            evidence.append(
                f"{n}/{len(fails)} failures ({share:.0%}) occurred in '{env}' "
                f"(fail rate {env_fail_rate:.0%} there vs {other_fail_rate:.0%} elsewhere)."
            )
            if env_fail_rate - other_fail_rate >= 0.25:
                suspect(ENVIRONMENT, "high" if other_fail_rate == 0 else "medium",
                        f"failures concentrate in environment '{env}'")
    elif envs_total == 1:
        evidence.append("All runs used a single environment, so environment effects cannot be isolated.")

    # ---- evidence 3: duration of failing vs passing runs
    fd, pd_ = fails["duration"].dropna(), passes["duration"].dropna()
    if len(fd) >= 2 and len(pd_) >= 2 and pd_.median() > 0:
        ratio = fd.median() / pd_.median()
        if ratio >= DURATION_RATIO_THRESHOLD:
            evidence.append(f"Failing runs are {ratio:.1f}x slower than passing runs "
                            f"(median {fd.median():.0f} vs {pd_.median():.0f}).")
            suspect(TIMING, "medium", f"failing runs take {ratio:.1f}x longer (typical of waits hitting their limit)")

    # ---- evidence 4: failures clustered in consecutive executions
    statuses = executed.sort_values("timestamp")["status"].tolist()
    if len(fails) >= 3:
        longest = streak = 0
        for s in statuses:
            streak = streak + 1 if s == "FAIL" else 0
            longest = max(longest, streak)
        if longest >= 3:
            evidence.append(f"Failures arrive in bursts (longest streak: {longest}), which often points to "
                            "shared infrastructure rather than test logic.")

    causes = sorted(suspected.values(), key=lambda c: ({"high": 0, "medium": 1, "low": 2}[c["confidence"]], c["category"]))
    if not causes:
        causes = [{"category": UNKNOWN, "confidence": "low",
                   "reasons": ["No known error signature or environment/duration pattern found; "
                               "richer error messages or logs are needed."]}]
    for c in causes:
        c["status"] = "suspected"  # never presented as proven

    return {
        "test_name": test_name,
        "evidence": evidence,
        "suspected_causes": causes,
        "top_errors": top_errors,
        "failures_by_environment": {str(k): int(v) for k, v in by_env.items()},
        "llm_summary": None,
    }


def _llm_prompt(analysis: dict, result: dict) -> str:
    errs = "\n".join(f"- ({e['count']}x) {redact(e['message'])}" for e in analysis["top_errors"]) or "- (none)"
    ev = "\n".join(f"- {e}" for e in analysis["evidence"])
    sus = "\n".join(f"- {c['category']} ({c['confidence']})" for c in analysis["suspected_causes"])
    return (
        f"Test: {result['test_name']}\nHistory (P=pass, F=fail, oldest first): {result['history']}\n"
        f"Flakiness score: {result['flakiness_score']}/100\n\nObserved evidence:\n{ev}\n\n"
        f"Top error messages:\n{errs}\n\nRule-based suspected causes:\n{sus}\n\n"
        "In <=120 words: confirm or challenge the suspected causes. Label statements clearly as "
        "'Evidence' (directly in the data) or 'Hypothesis' (inferred). Do not invent facts."
    )


LLM_SYSTEM = ("You are a senior QA automation engineer diagnosing flaky tests. "
              "Be concise, separate evidence from hypotheses, never claim certainty you do not have.")


def failure_analyzer_node(state: FlakyState) -> dict:
    df: pd.DataFrame = state["df"]
    results = {r["test_name"]: r for r in state.get("test_results", [])}
    use_llm = bool(state.get("use_llm"))
    analyses: dict[str, dict] = {}
    warnings: list[str] = []
    llm_down = False

    for name in state.get("flaky_tests", []):
        try:
            analysis = analyze_failures(name, df[df["test_name"] == name])
        except Exception as exc:  # isolate: one bad test must not abort the others
            warnings.append(f"Failure analysis failed for '{name}' ({type(exc).__name__}); skipped.")
            analyses[name] = {"test_name": name, "evidence": [], "top_errors": [], "failures_by_environment": {},
                              "suspected_causes": [{"category": UNKNOWN, "confidence": "low", "status": "suspected",
                                                    "reasons": ["Automatic analysis failed for this test."]}],
                              "llm_summary": None, "error": type(exc).__name__}
            continue
        if use_llm and not llm_down:
            try:
                analysis["llm_summary"] = ask_llm(LLM_SYSTEM, _llm_prompt(analysis, results[name]))
            except LLMUnavailableError as exc:
                warnings.append(f"LLM enrichment unavailable ({redact(str(exc))}); using rule-based analysis only.")
                llm_down = True  # don't hammer a failing API once per test
        analyses[name] = analysis

    return {
        "analyses": analyses,
        "warnings": warnings,
        "trace": [f"failure_analyzer: analysed {len(analyses)} flaky test(s)" + (" (+LLM)" if use_llm and not llm_down else "")],
    }
