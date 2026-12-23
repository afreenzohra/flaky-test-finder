"""Loading, validating and persisting test execution history.

Expected columns (case-insensitive, aliases accepted):

    test_name, execution_id, timestamp, status      -> required
    duration, error_message, environment            -> optional (defaults are filled in)
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["test_name", "execution_id", "timestamp", "status"]
OPTIONAL_COLUMNS = ["duration", "error_message", "environment"]
ALL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

COLUMN_ALIASES = {
    "test": "test_name", "name": "test_name", "testname": "test_name", "test_case": "test_name",
    "run_id": "execution_id", "build_id": "execution_id", "execution": "execution_id",
    "executionid": "execution_id", "build": "execution_id",
    "time": "timestamp", "date": "timestamp", "executed_at": "timestamp", "datetime": "timestamp",
    "result": "status", "outcome": "status",
    "duration_ms": "duration", "duration_s": "duration", "time_taken": "duration",
    "error": "error_message", "message": "error_message", "stack_trace": "error_message",
    "errormessage": "error_message",
    "env": "environment",
}

STATUS_MAP = {
    "PASS": "PASS", "PASSED": "PASS", "OK": "PASS", "SUCCESS": "PASS", "SUCCEEDED": "PASS", "GREEN": "PASS",
    "FAIL": "FAIL", "FAILED": "FAIL", "FAILURE": "FAIL", "ERROR": "FAIL", "BROKEN": "FAIL", "RED": "FAIL",
    "SKIP": "SKIP", "SKIPPED": "SKIP", "IGNORED": "SKIP", "XFAIL": "SKIP", "PENDING": "SKIP",
}

DEFAULT_HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "history.csv"
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_test_results.csv"


class DataValidationError(ValueError):
    """Raised when uploaded data cannot be used. ``errors`` lists every problem found."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class ValidatedData:
    df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _normalise_column(name: Any) -> str:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    return COLUMN_ALIASES.get(key, key)


def read_table(content: str | bytes, file_format: str | None = None) -> pd.DataFrame:
    """Parse CSV or JSON text/bytes into a raw DataFrame."""
    if isinstance(content, bytes):
        try:
            content = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DataValidationError(["File is not valid UTF-8 text."]) from exc
    if not content or not content.strip():
        raise DataValidationError(["The uploaded file is empty."])

    fmt = (file_format or "").lower().lstrip(".")
    if fmt not in {"csv", "json"}:
        fmt = "json" if content.lstrip()[0] in "[{" else "csv"

    try:
        if fmt == "json":
            payload = json.loads(content)
            if isinstance(payload, dict):
                for key in ("results", "records", "tests", "data"):
                    if isinstance(payload.get(key), list):
                        payload = payload[key]
                        break
                else:
                    raise DataValidationError(
                        ["JSON object must contain a list under 'results', 'records', 'tests' or 'data'."]
                    )
            if not isinstance(payload, list) or not all(isinstance(r, dict) for r in payload):
                raise DataValidationError(["JSON must be a list of objects (one per test execution)."])
            return pd.DataFrame(payload)
        return pd.read_csv(io.StringIO(content))
    except DataValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise DataValidationError([f"Invalid JSON: {exc.msg} (line {exc.lineno})."]) from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataValidationError([f"Invalid CSV: {exc}"]) from exc


def _parse_timestamps(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="ISO8601")
    missing = parsed.isna() & series.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(series[missing], errors="coerce", utc=True, format="mixed")
    return parsed


def validate_and_clean(raw: pd.DataFrame) -> ValidatedData:
    """Validate schema + values, normalise types and return a clean, time-ordered frame."""
    if raw is None or raw.empty:
        raise DataValidationError(["No test execution rows were found."])

    df = raw.copy()
    df.columns = [_normalise_column(c) for c in df.columns]
    if df.columns.duplicated().any():
        dupes = sorted(set(df.columns[df.columns.duplicated()]))
        raise DataValidationError([f"Duplicate columns after normalisation: {', '.join(dupes)}."])

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(
            [f"Missing required column(s): {', '.join(missing)}. Found: {', '.join(map(str, df.columns))}."]
        )

    warnings: list[str] = []
    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            warnings.append(f"Optional column '{col}' not provided; related analysis will be limited.")
            df[col] = pd.NA

    df = df[ALL_COLUMNS]
    total = len(df)

    # test_name / execution_id must be present
    df["test_name"] = df["test_name"].astype("string").str.strip()
    df["execution_id"] = df["execution_id"].astype("string").str.strip()
    blank = df["test_name"].isna() | (df["test_name"] == "") | df["execution_id"].isna() | (df["execution_id"] == "")
    if blank.any():
        warnings.append(f"Dropped {int(blank.sum())} row(s) with empty test_name or execution_id.")
        df = df[~blank]

    # status
    status = df["status"].astype("string").str.strip().str.upper().map(STATUS_MAP)
    bad_status = status.isna()
    if bad_status.any():
        examples = sorted(set(df.loc[bad_status, "status"].astype(str).head(20)))[:5]
        warnings.append(
            f"Dropped {int(bad_status.sum())} row(s) with unrecognised status (e.g. {', '.join(examples)})."
        )
    df = df.assign(status=status)[~bad_status]

    # timestamp
    ts = _parse_timestamps(df["timestamp"])
    bad_ts = ts.isna()
    if bad_ts.any():
        warnings.append(f"Dropped {int(bad_ts.sum())} row(s) with an unparseable timestamp.")
    df = df.assign(timestamp=ts)[~bad_ts]

    if df.empty:
        raise DataValidationError(
            [f"None of the {total} row(s) were valid (check status values and timestamp format)."]
        )

    # duration
    dur = pd.to_numeric(df["duration"], errors="coerce")
    non_numeric = dur.isna() & df["duration"].notna()
    negative = dur < 0
    if non_numeric.any() or negative.any():
        warnings.append(f"Ignored {int((non_numeric | negative).sum())} invalid duration value(s).")
    df["duration"] = dur.mask(negative)

    df["error_message"] = df["error_message"].astype("string").fillna("").astype(str).str.strip()
    df["environment"] = (
        df["environment"].astype("string").str.strip().replace("", pd.NA).fillna("unknown").astype(str)
    )
    df["test_name"] = df["test_name"].astype(str)
    df["execution_id"] = df["execution_id"].astype(str)
    df["status"] = df["status"].astype(str)

    dup = df.duplicated(subset=["test_name", "execution_id"], keep="last")
    if dup.any():
        warnings.append(f"Removed {int(dup.sum())} duplicate (test_name, execution_id) row(s); kept the latest.")
        df = df[~dup]

    df = df.sort_values(["timestamp", "test_name"], kind="stable").reset_index(drop=True)
    return ValidatedData(df=df, warnings=warnings)


def load_test_results(
    content: str | bytes | None = None,
    filename: str | None = None,
    path: str | Path | None = None,
    dataframe: pd.DataFrame | None = None,
) -> ValidatedData:
    """Single entry point used by the Collector agent."""
    if dataframe is not None:
        return validate_and_clean(dataframe)
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise DataValidationError([f"File not found: {p.name}"])
        return validate_and_clean(read_table(p.read_bytes(), p.suffix))
    if content is None:
        raise DataValidationError(["No input provided: supply a CSV/JSON file, a path or a DataFrame."])
    fmt = Path(filename).suffix if filename else None
    return validate_and_clean(read_table(content, fmt))


# ---------------------------------------------------------------- history store
def append_history(df: pd.DataFrame, history_path: str | Path = DEFAULT_HISTORY_PATH) -> int:
    """Merge ``df`` into the persistent history CSV. Returns the number of new rows stored."""
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if history_path.exists():
        existing = pd.read_csv(history_path, dtype=str).fillna("")
        before = len(existing)
        merged = pd.concat([existing, out.astype(str)], ignore_index=True)
    else:
        before = 0
        merged = out.astype(str)
    merged = merged.drop_duplicates(subset=["test_name", "execution_id"], keep="last")
    merged.to_csv(history_path, index=False)
    return len(merged) - before


def load_history(history_path: str | Path = DEFAULT_HISTORY_PATH) -> ValidatedData | None:
    history_path = Path(history_path)
    if not history_path.exists():
        return None
    return validate_and_clean(pd.read_csv(history_path))
