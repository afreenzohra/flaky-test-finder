"""Streamlit dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

import hashlib
from collections import Counter

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents.report_generator import report_to_csv, report_to_dataframe, report_to_pdf
from graph.workflow import run_workflow
from services import scoring
from services.data_processor import (DEFAULT_HISTORY_PATH, SAMPLE_PATH, append_history, load_history)
from services.llm import llm_available

st.set_page_config(page_title="Flaky Test Finder", page_icon="🧪", layout="wide")

COLORS = {scoring.STABLE: "#2e9e6b", scoring.POTENTIALLY_FLAKY: "#e8a317", scoring.HIGHLY_FLAKY: "#d64545",
          scoring.CONSISTENTLY_FAILING: "#7a3b9b", scoring.INSUFFICIENT_DATA: "#8a94a6"}

st.markdown("""
<style>
.block-container {padding-top: 1.4rem;}
div[data-testid="stMetric"] {background:#f5f7fb;border:1px solid #e3e8f1;border-radius:12px;padding:12px 14px;}
@media (prefers-color-scheme: dark){div[data-testid="stMetric"]{background:#1b2230;border-color:#2b3447;}}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Running LangGraph workflow…")
def analyse(content_key: str, raw: bytes | None, filename: str, source_path: str | None,
            min_runs: int, use_llm: bool) -> dict:
    kwargs = {"source_path": source_path} if source_path else {"raw_content": raw, "filename": filename}
    state = run_workflow(min_runs=min_runs, use_llm=use_llm, write_files=False, **kwargs)
    return dict(state)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🧪 Flaky Test Finder")
    st.caption("AI-powered test reliability analyzer · LangGraph")
    source = st.radio("Data source", ["Sample dataset", "Upload CSV / JSON", "Stored history"])
    upload = st.file_uploader("Test results", type=["csv", "json"]) if source == "Upload CSV / JSON" else None
    min_runs = st.slider("Minimum runs for a verdict", 3, 20, scoring.DEFAULT_MIN_RUNS)
    llm_ok = llm_available()
    use_llm = st.checkbox("Enrich with LLM analysis", value=False, disabled=not llm_ok,
                          help="Rules always run first. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env to enable.")
    if not llm_ok:
        st.caption("LLM not configured → deterministic analysis only.")
    save_history = st.checkbox("Save uploaded runs to history", value=False) if upload else False

if source == "Sample dataset":
    state = analyse("sample", None, "", str(SAMPLE_PATH), min_runs, False if not llm_ok else use_llm)
elif source == "Stored history":
    if load_history() is None:
        st.info("No stored history yet. Upload a file and tick **Save uploaded runs to history**.")
        st.stop()
    state = analyse(f"hist-{DEFAULT_HISTORY_PATH.stat().st_mtime}", None, "", str(DEFAULT_HISTORY_PATH),
                    min_runs, use_llm)
else:
    if upload is None:
        st.info("Upload a CSV or JSON file with columns: `test_name, execution_id, timestamp, status` "
                "(+ optional `duration, error_message, environment`), or switch to the sample dataset.")
        st.stop()
    raw = upload.getvalue()
    state = analyse(hashlib.sha256(raw).hexdigest(), raw, upload.name, None, min_runs, use_llm)

report = state["report"]
if report["status"] == "invalid_input":
    st.error("The uploaded data could not be analysed:")
    for e in report["errors"]:
        st.write(f"• {e}")
    st.stop()

if upload and save_history:
    added = append_history(state["df"])
    st.sidebar.success(f"Stored {added} new execution record(s).")

for w in report["warnings"]:
    st.warning(w)

df: pd.DataFrame = state["df"]
tests = pd.DataFrame(report["tests"])
tests["short_name"] = tests["test_name"].str.split("::").str[-1]
s = report["summary"]

st.header("QA Reliability Dashboard")
st.caption(f"{s['date_range']} · generated {report['generated_at']}")

c = st.columns(6)
c[0].metric("Tests analysed", s["total_tests"])
c[1].metric("Flaky tests", s["total_flaky"])
c[2].metric("Highly flaky", s["highly_flaky"])
c[3].metric("Stable", s["stable"])
c[4].metric("Consistently failing", s["consistently_failing"])
c[5].metric("Reliability", f"{s['reliability_pct']}%", help="Share of all executions that passed.")

# ------------------------------------------------------------------ filters
f1, f2, f3 = st.columns([2, 2, 2])
name_q = f1.text_input("Filter by test name", placeholder="e.g. checkout")
classes = f2.multiselect("Status", scoring.CLASSIFICATIONS, default=scoring.CLASSIFICATIONS)
lo, hi = f3.slider("Flakiness score", 0, 100, (0, 100))
view = tests[tests["classification"].isin(classes) & tests["flakiness_score"].between(lo, hi)]
if name_q:
    view = view[view["test_name"].str.contains(name_q, case=False, regex=False)]
names = view["test_name"].tolist()

tab_over, tab_hist, tab_trend, tab_rca, tab_fix, tab_rep = st.tabs(
    ["Overview", "Execution history", "Failure trends", "Root causes", "Recommended fixes", "Reports"])

with tab_over:
    left, right = st.columns([3, 2])
    if view.empty:
        left.info("No tests match the current filters.")
    else:
        bar = px.bar(view.sort_values("flakiness_score"), x="flakiness_score", y="short_name", orientation="h",
                     color="classification", color_discrete_map=COLORS, range_x=[0, 100],
                     labels={"flakiness_score": "Flakiness score (0-100)", "short_name": ""},
                     title="Flakiness score by test", hover_data=["runs", "fail_rate", "explanation"])
        bar.update_layout(height=max(360, 30 * len(view) + 120), legend_title_text="")
        left.plotly_chart(bar, width="stretch")
    counts = tests["classification"].value_counts().reset_index()
    counts.columns = ["classification", "tests"]
    pie = px.pie(counts, names="classification", values="tests", hole=0.55, color="classification",
                 color_discrete_map=COLORS, title="Test classification")
    right.plotly_chart(pie, width="stretch")
    st.dataframe(view[["test_name", "classification", "flakiness_score", "runs", "pass_rate", "fail_rate",
                       "transitions", "history", "explanation"]], hide_index=True, width="stretch",
                 column_config={"flakiness_score": st.column_config.ProgressColumn("score", min_value=0, max_value=100, format="%.1f"),
                                "history": st.column_config.TextColumn("history (P/F)")})
    st.caption("Consistently failing tests are **not** flaky - they never pass. They are listed separately so "
               "real regressions are not hidden inside the flaky bucket.")

with tab_hist:
    sub = df[df["test_name"].isin(names) & df["status"].isin(["PASS", "FAIL"])]
    if sub.empty:
        st.info("Nothing to show for the current filters.")
    else:
        order = sub.sort_values("timestamp").drop_duplicates("execution_id")["execution_id"].tolist()
        grid = sub.assign(v=sub["status"].map({"PASS": 1, "FAIL": 0})).pivot(
            index="test_name", columns="execution_id", values="v").reindex(columns=order)
        heat = go.Figure(go.Heatmap(z=grid.values, x=grid.columns, y=grid.index, xgap=2, ygap=2, showscale=False,
                                    colorscale=[[0, "#d64545"], [1, "#2e9e6b"]], zmin=0, zmax=1,
                                    hovertemplate="%{y}<br>%{x}: %{z}<extra>1=PASS, 0=FAIL</extra>"))
        heat.update_layout(title="Execution history (green = pass, red = fail, blank = not run)",
                           height=max(320, 28 * len(grid) + 140), xaxis_title="Execution")
        st.plotly_chart(heat, width="stretch")
        pick = st.selectbox("Inspect a test", names)
        one = df[df["test_name"] == pick].sort_values("timestamp")
        dur = px.scatter(one, x="timestamp", y="duration", color="status", symbol="environment",
                         color_discrete_map={"PASS": "#2e9e6b", "FAIL": "#d64545", "SKIP": "#8a94a6"},
                         title="Duration per execution", labels={"duration": "duration"})
        st.plotly_chart(dur, width="stretch")
        st.dataframe(one[["timestamp", "execution_id", "status", "duration", "environment", "error_message"]],
                     hide_index=True, width="stretch")

with tab_trend:
    fails = df[(df["status"] == "FAIL") & df["test_name"].isin(names)].copy()
    if fails.empty:
        st.success("No failures for the current filters.")
    else:
        fails["day"] = fails["timestamp"].dt.strftime("%Y-%m-%d")
        by_day = fails.groupby(["day", "environment"]).size().reset_index(name="failures")
        st.plotly_chart(px.bar(by_day, x="day", y="failures", color="environment", title="Failures per day"),
                        width="stretch")
        per_test = fails.groupby("test_name").size().sort_values().reset_index(name="failures")
        st.plotly_chart(px.bar(per_test, x="failures", y="test_name", orientation="h", title="Failures per test"),
                        width="stretch")
        exe = df[df["status"].isin(["PASS", "FAIL"]) & df["test_name"].isin(names)]
        rate = exe.assign(fail=(exe["status"] == "FAIL")).groupby("execution_id", sort=False)["fail"].mean().mul(100)
        order = exe.sort_values("timestamp").drop_duplicates("execution_id")["execution_id"]
        st.plotly_chart(px.line(rate.reindex(order).reset_index(), x="execution_id", y="fail", markers=True,
                                title="Failure rate per execution (%)", labels={"fail": "failure %"}),
                        width="stretch")

with tab_rca:
    flaky_view = [t for t in report["tests"] if t["test_name"] in names and t["classification"] in scoring.FLAKY_CLASSIFICATIONS]
    if not flaky_view:
        st.info("No flaky tests for the current filters.")
    else:
        cause_counts = Counter(c["category"] for t in flaky_view for c in t["suspected_causes"][:1])
        st.plotly_chart(px.bar(pd.DataFrame(cause_counts.items(), columns=["cause", "tests"]), x="cause", y="tests",
                               title="Leading suspected cause per flaky test"), width="stretch")
        for t in flaky_view:
            with st.expander(f"{t['test_name']} - {t['classification']} ({t['flakiness_score']})"):
                a, b = st.columns(2)
                a.markdown("**Evidence** _(measured from the data)_")
                for e in t["evidence"]:
                    a.write(f"• {e}")
                if t["top_errors"]:
                    a.markdown("**Top error messages**")
                    for e in t["top_errors"]:
                        a.code(f"{e['count']}x  {e['message']}", language=None)
                b.markdown("**Suspected root causes** _(hypotheses, not proven)_")
                for cause in t["suspected_causes"]:
                    b.write(f"• **{cause['category']}** - {cause['confidence']} confidence")
                    for r in cause["reasons"]:
                        b.caption(f"   because {r}")
                if t.get("llm_summary"):
                    st.info(f"**AI commentary:** {t['llm_summary']}")

with tab_fix:
    shown = False
    for t in report["tests"]:
        if t["test_name"] in names and t["recommendations"]:
            shown = True
            with st.expander(f"{t['test_name']} ({t['classification']})"):
                st.dataframe(pd.DataFrame(t["recommendations"])[["priority", "area", "action", "addresses"]],
                             hide_index=True, width="stretch")
    if not shown:
        st.info("No recommendations to show for the current filters.")

with tab_rep:
    st.write("Download the full reliability report (all tests, evidence, causes and fixes).")
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Download CSV", report_to_csv(report), "flaky_report.csv", "text/csv")
    d2.download_button("⬇ Download PDF", report_to_pdf(report), "flaky_report.pdf", "application/pdf")
    st.dataframe(report_to_dataframe(report), hide_index=True, width="stretch")
    with st.expander("Workflow trace (LangGraph node execution order)"):
        for step in report["trace"]:
            st.write(f"→ {step}")
