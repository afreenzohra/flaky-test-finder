"""Agent 1 - Test Result Collector: parse + validate uploaded execution history."""
from __future__ import annotations

from graph.state import FlakyState
from services.data_processor import DataValidationError, load_test_results


def collector_node(state: FlakyState) -> dict:
    try:
        result = load_test_results(
            content=state.get("raw_content"),
            filename=state.get("filename"),
            path=state.get("source_path"),
            dataframe=state.get("dataframe"),
        )
    except DataValidationError as exc:
        return {
            "is_valid": False,
            "validation_errors": exc.errors,
            "trace": [f"collector: INVALID input ({len(exc.errors)} error(s))"],
        }
    except Exception as exc:  # never let a parser bug crash the graph
        return {
            "is_valid": False,
            "validation_errors": [f"Unexpected error while reading input: {type(exc).__name__}"],
            "trace": ["collector: unexpected error"],
        }

    df = result.df
    return {
        "df": df,
        "is_valid": True,
        "validation_errors": [],
        "warnings": result.warnings,
        "trace": [
            f"collector: {len(df)} rows, {df['test_name'].nunique()} tests, "
            f"{df['execution_id'].nunique()} executions"
        ],
    }
