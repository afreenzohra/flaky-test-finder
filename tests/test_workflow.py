import pandas as pd
import pytest
from fastapi.testclient import TestClient

import agents.failure_analyzer as fa_mod
import agents.recommendation as rec_mod
from agents.report_generator import report_to_csv, report_to_pdf
from graph.workflow import get_app, run_workflow
from main import app
from services import scoring
from services.data_processor import SAMPLE_PATH
from services.llm import LLMUnavailableError

from tests.test_detector import make_df


def run(df: pd.DataFrame, **kw):
    return run_workflow(dataframe=df, write_files=False, **kw)


def test_graph_is_a_real_langgraph_with_expected_nodes():
    graph = get_app().get_graph()
    assert {"collector", "detector", "failure_analyzer", "recommendation", "report", "invalid_input"} <= set(graph.nodes)
    # conditional branches exist
    targets = {(e.source, e.target) for e in graph.edges}
    assert ("collector", "invalid_input") in targets and ("detector", "report") in targets
    assert ("detector", "failure_analyzer") in targets


def test_sample_dataset_end_to_end():
    state = run_workflow(source_path=str(SAMPLE_PATH), write_files=False)
    report = state["report"]
    assert report["status"] == "ok"
    s = report["summary"]
    assert s["total_tests"] == 14 and s["total_flaky"] >= 5 and s["highly_flaky"] >= 1
    assert s["stable"] >= 3 and s["consistently_failing"] >= 2 and s["insufficient_data"] == 1
    by_name = {t["test_name"].split("::")[1]: t for t in report["tests"]}
    assert by_name["test_legacy_tax_calc"]["classification"] == scoring.CONSISTENTLY_FAILING
    assert by_name["test_payment_refund"]["classification"] == scoring.CONSISTENTLY_FAILING  # regression
    assert by_name["test_new_profile_page"]["classification"] == scoring.INSUFFICIENT_DATA
    assert by_name["test_login_valid_user"]["classification"] == scoring.STABLE
    assert by_name["test_checkout_payment_flow"]["classification"] in scoring.FLAKY_CLASSIFICATIONS
    # every flaky test got evidence, causes and fixes
    for t in report["tests"]:
        if t["classification"] in scoring.FLAKY_CLASSIFICATIONS:
            assert t["suspected_causes"] and t["recommendations"] and t["evidence"]
    assert [x.split(":")[0] for x in state["trace"]] == ["collector", "detector", "failure_analyzer", "recommendation", "report"]


def test_sample_root_causes_match_designed_scenarios():
    state = run_workflow(source_path=str(SAMPLE_PATH), write_files=False)
    top = {t["test_name"].split("::")[1]: t["suspected_causes"][0]["category"]
           for t in state["report"]["tests"] if t["suspected_causes"]}
    assert top["test_checkout_payment_flow"] == fa_mod.NETWORK
    assert top["test_dashboard_widgets_load"] == fa_mod.TIMING
    assert top["test_add_to_cart_button"] == fa_mod.LOCATOR
    assert top["test_create_user_unique_email"] == fa_mod.DATA
    assert top["test_inventory_concurrent_update"] == fa_mod.RACE
    assert top["test_export_report_pdf"] == fa_mod.ENVIRONMENT


def test_invalid_data_takes_conditional_branch_and_skips_analysis():
    state = run_workflow(raw_content="a,b\n1,2\n", filename="bad.csv", write_files=False)
    assert state["is_valid"] is False
    assert state["report"]["status"] == "invalid_input"
    assert any("Missing required column" in e for e in state["report"]["errors"])
    assert state["trace"][-1].startswith("invalid_input")
    assert not any(t.startswith(("detector", "failure_analyzer")) for t in state["trace"])


def test_no_flaky_tests_skips_ai_stages():
    state = run(make_df("t", "P" * 10))
    names = [t.split(":")[0] for t in state["trace"]]
    assert "failure_analyzer" not in names and "recommendation" not in names
    assert names[-1] == "report" and state["report"]["summary"]["total_flaky"] == 0


def test_llm_failure_falls_back_to_rules_without_leaking_key(monkeypatch):
    def boom(*a, **k):
        raise LLMUnavailableError("401 Unauthorized sk-SECRETSECRET123456")

    monkeypatch.setattr(fa_mod, "ask_llm", boom)
    monkeypatch.setattr(rec_mod, "ask_llm", boom)
    state = run(make_df("t", "PFPFPFPFPF", errors=["TimeoutError: timed out"] * 10), use_llm=True)
    assert state["report"]["status"] == "ok"
    t = state["report"]["tests"][0]
    assert t["suspected_causes"] and t["recommendations"] and t["llm_summary"] is None
    assert any("LLM" in w for w in state["warnings"])
    assert "SECRETSECRET" not in " ".join(state["warnings"])


def test_llm_enrichment_used_when_available(monkeypatch):
    monkeypatch.setattr(fa_mod, "ask_llm", lambda s, p: "Evidence: timeouts. Hypothesis: slow API.")
    monkeypatch.setattr(rec_mod, "ask_llm", lambda s, p: "Use expect(locator).toBeVisible().")
    state = run(make_df("t", "PFPFPFPFPF", errors=["TimeoutError: timed out"] * 10), use_llm=True)
    t = state["report"]["tests"][0]
    assert t["llm_summary"].startswith("Evidence")
    assert t["recommendations"][0]["area"] == "AI suggestion"


def test_failure_analysis_error_is_isolated_per_test(monkeypatch):
    real = fa_mod.analyze_failures

    def flaky_analyzer(name, group):
        if name == "bad":
            raise RuntimeError("parser exploded")
        return real(name, group)

    monkeypatch.setattr(fa_mod, "analyze_failures", flaky_analyzer)
    df = pd.concat([make_df("bad", "PFPFPFPF"), make_df("good", "PFPFPFPF", errors=["timeout"] * 8)], ignore_index=True)
    state = run(df)
    assert state["report"]["status"] == "ok"
    tests = {t["test_name"]: t for t in state["report"]["tests"]}
    assert tests["bad"]["suspected_causes"][0]["category"] == fa_mod.UNKNOWN
    assert tests["good"]["suspected_causes"]
    assert any("'bad'" in w for w in state["warnings"])


def test_collector_unexpected_error_does_not_crash(monkeypatch):
    import agents.collector as col

    monkeypatch.setattr(col, "load_test_results", lambda **k: (_ for _ in ()).throw(RuntimeError("x")))
    state = run_workflow(raw_content="x", write_files=False)
    assert state["report"]["status"] == "invalid_input"


def test_reports_written_and_downloadable(tmp_path):
    state = run_workflow(source_path=str(SAMPLE_PATH), write_files=True, reports_dir=str(tmp_path))
    paths = state["report_paths"]
    assert (tmp_path / paths["csv"].split("\\")[-1].split("/")[-1]).exists()
    assert open(paths["pdf"], "rb").read(5) == b"%PDF-"
    csv_text = report_to_csv(state["report"])
    assert "test_name,classification,flakiness_score" in csv_text.splitlines()[0]
    assert report_to_pdf(state["report"])[:5] == b"%PDF-"


def test_pdf_for_report_without_flaky_tests():
    state = run(make_df("t", "P" * 6))
    assert report_to_pdf(state["report"])[:5] == b"%PDF-"


def test_min_runs_parameter_is_respected():
    assert run(make_df("t", "PFPF"), min_runs=5)["report"]["tests"][0]["classification"] == scoring.INSUFFICIENT_DATA
    assert run(make_df("t", "PFPF"), min_runs=4)["report"]["tests"][0]["classification"] in scoring.FLAKY_CLASSIFICATIONS


# ------------------------------------------------------------- API
client = TestClient(app)


def test_api_health_does_not_expose_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-appear-123456")
    body = client.get("/health").text
    assert "sk-should" not in body and '"status":"ok"' in body.replace(" ", "")


def test_api_sample_and_upload_and_invalid():
    r = client.get("/analyze/sample")
    assert r.status_code == 200 and r.json()["summary"]["total_tests"] == 14
    up = client.post("/analyze", files={"file": ("r.csv", SAMPLE_PATH.read_bytes(), "text/csv")})
    assert up.status_code == 200
    bad = client.post("/analyze", files={"file": ("r.csv", b"x,y\n1,2\n", "text/csv")})
    assert bad.status_code == 422 and bad.json()["detail"]["errors"]
    pdf = client.post("/report?format=pdf", files={"file": ("r.csv", SAMPLE_PATH.read_bytes(), "text/csv")})
    assert pdf.status_code == 200 and pdf.content[:5] == b"%PDF-"
