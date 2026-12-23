"""Shared LangGraph state.

Every agent (graph node) reads from and writes partial updates to this state.
``warnings`` and ``trace`` use an additive reducer so that each node can append
without overwriting what earlier nodes recorded.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class FlakyState(TypedDict, total=False):
    # ---- inputs
    raw_content: str | bytes          # uploaded CSV/JSON text
    filename: str                     # used to infer the format
    source_path: str                  # alternative to raw_content
    dataframe: Any                    # alternative: an already-loaded pandas DataFrame
    min_runs: int                     # minimum runs before a verdict is given
    use_llm: bool                     # opt-in LLM enrichment (rules always run first)
    write_files: bool                 # persist CSV/PDF reports to disk
    reports_dir: str

    # ---- Agent 1: collector
    df: Any                           # validated pandas DataFrame
    is_valid: bool
    validation_errors: list[str]

    # ---- Agent 2: detector
    test_results: list[dict]          # one entry per test (metrics, score, classification)
    flaky_tests: list[str]            # names that need root-cause analysis

    # ---- Agent 3: failure analyzer
    analyses: dict[str, dict]

    # ---- Agent 4: recommendations
    recommendations: dict[str, list[dict]]

    # ---- Agent 5: report
    report: dict
    report_paths: dict[str, str]

    # ---- cross-cutting (additive)
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
