import json

import pandas as pd
import pytest

from agents import failure_analyzer as fa
from agents.detector import analyze_test, detect_flaky_tests
from services import scoring
from services.data_processor import DataValidationError, append_history, load_history, load_test_results


def make_df(name: str, seq: str, envs=None, errors=None, durations=None) -> pd.DataFrame:
    rows = []
    for i, ch in enumerate(seq):
        status = {"P": "PASS", "F": "FAIL", "S": "SKIP"}[ch]
        rows.append({
            "test_name": name, "execution_id": f"run-{i}",
            "timestamp": pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(hours=6 * i),
            "status": status,
            "duration": (durations[i] if durations else 1000),
            "error_message": (errors[i] if errors and status == "FAIL" else ""),
            "environment": (envs[i] if envs else "ci"),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------- detection
def test_stable_test_detected():
    r = analyze_test("t", make_df("t", "P" * 10))
    assert r["classification"] == scoring.STABLE and r["flakiness_score"] == 0


def test_flaky_test_detected():
    r = analyze_test("t", make_df("t", "PFPPFPFPPF"))
    assert r["classification"] in scoring.FLAKY_CLASSIFICATIONS
    assert r["flakiness_score"] > 0 and r["history"] == "PFPPFPFPPF"


def test_consistently_failing_not_classified_as_flaky():
    r = analyze_test("t", make_df("t", "F" * 10))
    assert r["classification"] == scoring.CONSISTENTLY_FAILING
    assert r["fail_rate"] == 100.0 and r["flakiness_score"] == 0


def test_insufficient_history():
    r = analyze_test("t", make_df("t", "PF"))
    assert r["classification"] == scoring.INSUFFICIENT_DATA
    assert "at least" in r["explanation"]


def test_skipped_runs_are_ignored():
    r = analyze_test("t", make_df("t", "PSPSPSPSPSPP"))
    assert r["runs"] == 7 and r["skipped"] == 5
    assert r["classification"] == scoring.STABLE


def test_detect_sorts_by_score_and_groups_by_test():
    df = pd.concat([make_df("stable", "P" * 8), make_df("flaky", "PFPFPFPF")], ignore_index=True)
    out = detect_flaky_tests(df)
    assert [r["test_name"] for r in out] == ["flaky", "stable"]


# ------------------------------------------------------------- input validation
CSV_OK = (
    "test_name,execution_id,timestamp,status,duration,error_message,environment\n"
    + "".join(f"t1,r{i},2026-12-0{i + 1}T10:00:00Z,{'PASS' if i % 2 else 'FAIL'},100,,ci\n" for i in range(6))
)


def test_valid_csv_loads():
    res = load_test_results(content=CSV_OK, filename="x.csv")
    assert len(res.df) == 6 and set(res.df["status"]) == {"PASS", "FAIL"}
    assert str(res.df["timestamp"].dt.tz) == "UTC"


def test_missing_required_column_raises_with_column_name():
    bad = "test_name,execution_id,status\nt1,r1,PASS\n"
    with pytest.raises(DataValidationError) as exc:
        load_test_results(content=bad, filename="x.csv")
    assert "timestamp" in str(exc.value)


def test_optional_columns_missing_gives_warnings_not_errors():
    res = load_test_results(content="test_name,execution_id,timestamp,status\nt,r1,2026-12-01,PASS\n", filename="a.csv")
    assert any("duration" in w for w in res.warnings) and (res.df["environment"] == "unknown").all()


def test_column_aliases_and_status_synonyms():
    csv = "Test,Run ID,Date,Result\nt,r1,2026-12-01T00:00:00Z,passed\nt,r2,2026-12-02T00:00:00Z,Failed\n"
    res = load_test_results(content=csv, filename="a.csv")
    assert res.df["status"].tolist() == ["PASS", "FAIL"]


def test_invalid_rows_dropped_with_warning_but_all_invalid_raises():
    csv = "test_name,execution_id,timestamp,status\nt,r1,2026-12-01,PASS\nt,r2,not-a-date,PASS\nt,r3,2026-12-03,WEIRD\n"
    res = load_test_results(content=csv, filename="a.csv")
    assert len(res.df) == 1 and len(res.warnings) >= 2
    with pytest.raises(DataValidationError):
        load_test_results(content="test_name,execution_id,timestamp,status\nt,r1,nope,WEIRD\n", filename="a.csv")


@pytest.mark.parametrize("content", ["", "   \n", b""])
def test_empty_input_rejected(content):
    with pytest.raises(DataValidationError):
        load_test_results(content=content, filename="a.csv")


def test_no_input_at_all_rejected():
    with pytest.raises(DataValidationError):
        load_test_results()


def test_header_only_csv_rejected():
    with pytest.raises(DataValidationError):
        load_test_results(content="test_name,execution_id,timestamp,status\n", filename="a.csv")


def test_invalid_json_rejected():
    with pytest.raises(DataValidationError):
        load_test_results(content="{not json", filename="a.json")
    with pytest.raises(DataValidationError):
        load_test_results(content='{"foo": 1}', filename="a.json")


def test_json_formats_supported():
    rec = [{"test_name": "t", "execution_id": "r1", "timestamp": "2026-12-01T00:00:00Z", "status": "PASS"}]
    assert len(load_test_results(content=json.dumps(rec), filename="a.json").df) == 1
    assert len(load_test_results(content=json.dumps({"results": rec}), filename="a.json").df) == 1


def test_duplicates_removed_and_negative_duration_ignored():
    csv = ("test_name,execution_id,timestamp,status,duration\n"
           "t,r1,2026-12-01,PASS,-5\nt,r1,2026-12-01,FAIL,10\n")
    res = load_test_results(content=csv, filename="a.csv")
    assert len(res.df) == 1 and res.df.iloc[0]["status"] == "FAIL"


def test_missing_file_path_rejected(tmp_path):
    with pytest.raises(DataValidationError):
        load_test_results(path=tmp_path / "nope.csv")


def test_history_append_is_idempotent(tmp_path):
    df = load_test_results(content=CSV_OK, filename="a.csv").df
    path = tmp_path / "hist.csv"
    assert append_history(df, path) == 6
    assert append_history(df, path) == 0
    assert len(load_history(path).df) == 6


# ------------------------------------------------------------- failure analyzer
@pytest.mark.parametrize("msg,category", [
    ("TimeoutError: Timed out 5000ms waiting for selector", fa.TIMING),
    ("502 Bad Gateway from payments-api", fa.NETWORK),
    ("ECONNRESET: connection reset by peer", fa.NETWORK),
    ("NoSuchElementException: Unable to locate element", fa.LOCATOR),
    ("IntegrityError: duplicate key value violates unique constraint", fa.DATA),
    ("OptimisticLockError: version conflict (409)", fa.RACE),
    ("OutOfMemoryError: container OOMKilled", fa.ENVIRONMENT),
])
def test_error_signatures(msg, category):
    assert category in fa.classify_message(msg)


def test_unknown_message_has_no_category():
    assert fa.classify_message("AssertionError: expected 1 got 2") == []
    assert fa.classify_message("") == []


def test_analysis_separates_evidence_from_suspected_causes():
    errs = ["TimeoutError: timed out waiting for selector"] * 4
    seq = "PFPFPFPF"
    df = make_df("t", seq, errors=[errs[0] if c == "F" else "" for c in seq])
    out = fa.analyze_failures("t", df)
    assert out["evidence"] and all(isinstance(e, str) for e in out["evidence"])
    top = out["suspected_causes"][0]
    assert top["category"] == fa.TIMING and top["confidence"] == "high" and top["status"] == "suspected"


def test_environment_concentration_is_flagged():
    envs = ["a", "b"] * 6
    seq = "PFPFPFPFPFPF"  # every failure lands on env "b"
    df = make_df("t", seq, envs=envs, errors=["boom"] * 12)
    out = fa.analyze_failures("t", df)
    assert any(c["category"] == fa.ENVIRONMENT for c in out["suspected_causes"])
    assert any("'b'" in e for e in out["evidence"])


def test_slow_failures_point_to_timing():
    seq = "PFPFPFPF"
    dur = [1000 if c == "P" else 3000 for c in seq]
    out = fa.analyze_failures("t", make_df("t", seq, durations=dur))
    assert any(c["category"] == fa.TIMING for c in out["suspected_causes"])


def test_no_signals_yields_unknown_low_confidence():
    out = fa.analyze_failures("t", make_df("t", "PFPFPF", errors=["weird"] * 6))
    assert out["suspected_causes"][0]["category"] == fa.UNKNOWN
    assert out["suspected_causes"][0]["confidence"] == "low"


def test_no_failures_handled():
    out = fa.analyze_failures("t", make_df("t", "PPPPP"))
    assert out["suspected_causes"] == []
