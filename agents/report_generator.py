"""Agent 5 - Report Generator: assembles the reliability report and renders CSV / PDF."""
from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from graph.state import FlakyState
from services import scoring

DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def build_report(state: FlakyState) -> dict:
    results = state.get("test_results", [])
    analyses = state.get("analyses", {})
    recs = state.get("recommendations", {})
    df: pd.DataFrame = state["df"]

    counts = {c: sum(1 for r in results if r["classification"] == c) for c in scoring.CLASSIFICATIONS}
    executed = df[df["status"].isin(["PASS", "FAIL"])]
    reliability = round(float(100 * (executed["status"] == "PASS").mean()), 1) if len(executed) else 0.0

    tests = []
    for r in results:
        entry = dict(r)
        entry["evidence"] = analyses.get(r["test_name"], {}).get("evidence", [])
        entry["suspected_causes"] = analyses.get(r["test_name"], {}).get("suspected_causes", [])
        entry["top_errors"] = analyses.get(r["test_name"], {}).get("top_errors", [])
        entry["llm_summary"] = analyses.get(r["test_name"], {}).get("llm_summary")
        entry["recommendations"] = recs.get(r["test_name"], [])
        tests.append(entry)

    return {
        "status": "ok",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "summary": {
            "total_tests": len(results),
            "total_executions": int(len(executed)),
            "stable": counts[scoring.STABLE],
            "potentially_flaky": counts[scoring.POTENTIALLY_FLAKY],
            "highly_flaky": counts[scoring.HIGHLY_FLAKY],
            "total_flaky": counts[scoring.POTENTIALLY_FLAKY] + counts[scoring.HIGHLY_FLAKY],
            "consistently_failing": counts[scoring.CONSISTENTLY_FAILING],
            "insufficient_data": counts[scoring.INSUFFICIENT_DATA],
            "reliability_pct": float(reliability),
            "date_range": f"{df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}",
        },
        "tests": tests,
        "warnings": list(state.get("warnings", [])),
        "trace": list(state.get("trace", [])),
    }


# ------------------------------------------------------------------ renderers
def report_to_dataframe(report: dict) -> pd.DataFrame:
    rows = []
    for t in report.get("tests", []):
        rows.append({
            "test_name": t["test_name"],
            "classification": t["classification"],
            "flakiness_score": t["flakiness_score"],
            "runs": t["runs"],
            "pass_rate_pct": t["pass_rate"],
            "fail_rate_pct": t["fail_rate"],
            "pass_fail_switches": t["transitions"],
            "execution_history": t["history"],
            "environments": ", ".join(t["environments"]),
            "explanation": t["explanation"],
            "evidence": " | ".join(t.get("evidence", [])),
            "suspected_causes": " | ".join(f"{c['category']} ({c['confidence']})" for c in t.get("suspected_causes", [])),
            "recommendations": " | ".join(f"[{r['priority']}] {r['action']}" for r in t.get("recommendations", [])),
        })
    return pd.DataFrame(rows)


def report_to_csv(report: dict) -> str:
    return report_to_dataframe(report).to_csv(index=False)


def report_to_pdf(report: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Flaky Test Reliability Report")
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["BodyText"], fontSize=8.5, leading=11)
    cell = ParagraphStyle("cell", parent=ss["BodyText"], fontSize=8, leading=10)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#1f3a5f"))
    story = [Paragraph("Flaky Test Finder - QA Reliability Report", ss["Title"]),
             Paragraph(f"Generated {report['generated_at']}", small), Spacer(1, 8)]

    s = report["summary"]
    kpis = [["Tests analysed", s["total_tests"], "Executions", s["total_executions"]],
            ["Stable", s["stable"], "Reliability (pass rate)", f"{s['reliability_pct']}%"],
            ["Potentially flaky", s["potentially_flaky"], "Highly flaky", s["highly_flaky"]],
            ["Consistently failing", s["consistently_failing"], "Insufficient data", s["insufficient_data"]]]
    t = Table(kpis, colWidths=[4.2 * cm, 3.2 * cm, 5 * cm, 3.2 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f7")),
                           ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef2f7")),
                           ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    story += [t, Spacer(1, 4), Paragraph(f"Period: {s['date_range']}. Flakiness = a test that both passes and fails "
                                         "intermittently; consistently failing tests are reported separately.", small)]

    if report.get("warnings"):
        story += [Spacer(1, 6), Paragraph("<b>Notes:</b> " + escape("; ".join(report["warnings"])), small)]

    tests = report["tests"]
    story += [Paragraph("Test overview", h2)]
    rows = [["Test", "Class", "Score", "Runs", "Fail %", "History"]]
    for x in tests:
        hist = x["history"] if len(x["history"]) <= 40 else "..." + x["history"][-37:]
        rows.append([Paragraph(escape(x["test_name"]), cell), Paragraph(x["classification"], cell),
                     x["flakiness_score"], x["runs"], x["fail_rate"], Paragraph(f"<font name='Courier'>{hist}</font>", cell)])
    ov = Table(rows, colWidths=[6 * cm, 2.9 * cm, 1.3 * cm, 1.2 * cm, 1.4 * cm, 4.8 * cm], repeatRows=1)
    ov.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8),
                            ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(ov)

    flaky = [x for x in tests if x["classification"] in scoring.FLAKY_CLASSIFICATIONS]
    story.append(Paragraph("Flaky test details", h2))
    if not flaky:
        story.append(Paragraph("No flaky tests detected.", small))
    for x in flaky:
        story += [Spacer(1, 6),
                  Paragraph(f"<b>{escape(x['test_name'])}</b> - {x['classification']} (score {x['flakiness_score']}/100)",
                            ss["BodyText"]),
                  Paragraph(escape(x["explanation"]), small),
                  Paragraph("<b>Evidence (measured):</b>", small)]
        story += [Paragraph("&bull; " + escape(e), small) for e in x["evidence"]] or [Paragraph("&bull; none", small)]
        story.append(Paragraph("<b>Suspected causes (hypotheses):</b>", small))
        story += [Paragraph(f"&bull; {escape(c['category'])} - {c['confidence']} confidence", small)
                  for c in x["suspected_causes"]]
        if x.get("llm_summary"):
            story.append(Paragraph("<b>AI commentary:</b> " + escape(x["llm_summary"]), small))
        story.append(Paragraph("<b>Recommendations:</b>", small))
        story += [Paragraph(f"&bull; [{r['priority']}] {escape(r['action'])}", small) for r in x["recommendations"]]

    others = [x for x in tests if x["classification"] == scoring.CONSISTENTLY_FAILING]
    if others:
        story.append(Paragraph("Consistently failing (not flaky - fix or quarantine)", h2))
        story += [Paragraph(f"&bull; <b>{escape(x['test_name'])}</b>: {escape(x['explanation'])}", small) for x in others]

    doc.build(story)
    return buf.getvalue()


def write_reports(report: dict, reports_dir: str | Path) -> dict[str, str]:
    out = Path(reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path, pdf_path = out / f"flaky_report_{stamp}.csv", out / f"flaky_report_{stamp}.pdf"
    csv_path.write_text(report_to_csv(report), encoding="utf-8")
    pdf_path.write_bytes(report_to_pdf(report))
    return {"csv": str(csv_path), "pdf": str(pdf_path)}


def report_node(state: FlakyState) -> dict:
    report = build_report(state)
    paths: dict[str, str] = {}
    warnings: list[str] = []
    if state.get("write_files", True):
        try:
            paths = write_reports(report, state.get("reports_dir") or DEFAULT_REPORTS_DIR)
        except OSError as exc:
            warnings.append(f"Could not write report files ({type(exc).__name__}); download from memory instead.")
    return {"report": report, "report_paths": paths, "warnings": warnings,
            "trace": [f"report: built report ({len(report['tests'])} tests)" + (f", wrote {list(paths)}" if paths else "")]}


def invalid_input_node(state: FlakyState) -> dict:
    """Terminal node for the invalid-data branch: a structured error report, no files."""
    errors = state.get("validation_errors", [])
    return {
        "report": {"status": "invalid_input", "errors": errors, "tests": [], "summary": {}, "warnings": [],
                   "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")},
        "report_paths": {},
        "trace": ["invalid_input: workflow stopped, nothing analysed"],
    }
